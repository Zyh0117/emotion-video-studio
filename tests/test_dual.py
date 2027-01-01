"""Tests for dual-subject A/B tracking, keyframes, prompts, Omni parsing, and builder schema."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock as um

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helpers import synthetic_cfg, synthetic_job  # noqa: E402
from studio import emotion_builder, keyframes, tracking  # noqa: E402
from studio.llm import analyze, prompts  # noqa: E402


class DualSubjectTests(unittest.TestCase):
    def test_keyframes_merges_extra_track_change_points(self):
        faces, asr = synthetic_job()
        faces["duration"] = 30.0
        faces["outro_start"] = 30.0
        faces["cuts"] = []
        faces["freeze_runs"] = []
        faces["shots"] = [{"start": 0.0, "end": 30.0}]
        asr["segments"] = []
        asr["energy"] = [[i * 0.5, 0.1] for i in range(60)]
        cfg = synthetic_cfg()
        cfg["keyframes"]["budget"] = 10
        cfg["keyframes"]["per_seconds"] = 3.0
        cfg["keyframes"]["min_gap"] = 1.0
        ts = [round(i * 0.5, 2) for i in range(60)]
        trk_a = {
            "duration": 30.0, "outro_start": 30.0, "cuts": [],
            "samples": [[t, [0.1, 0.1, 0.2, 0.2], 0.0] for t in ts],
            "motion": [[t, 0.01] for t in ts],
            "expr": [[t, [0.9, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01]] for t in ts],
        }
        # Subject B spikes strongly around t=15.0s
        trk_b = {
            "duration": 30.0, "outro_start": 30.0, "cuts": [],
            "samples": [[t, [0.6, 0.1, 0.2, 0.2], 0.0] for t in ts],
            "motion": [[t, 0.9 if 14.5 <= t <= 15.5 else 0.01] for t in ts],
            "expr": [[t, [0.05, 0.85, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01] if t >= 15.0 else [0.9, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01]] for t in ts],
        }
        kfs = keyframes.select_keyframes(faces, trk_a, asr, cfg, extra_track=trk_b)
        self.assertTrue(any(13.8 <= k["t"] <= 16.2 for k in kfs), [k["t"] for k in kfs])

    def test_dual_boxes_drawn_green_and_blue(self):
        cfg = synthetic_cfg()
        cfg["llm"]["model"] = "qwen3.8-omni-flash-realtime"
        cfg["llm"]["api_key"] = "k"
        with tempfile.TemporaryDirectory() as d:
            jd = Path(d)
            ok, buf = cv2.imencode(".jpg", np.zeros((200, 200, 3), dtype=np.uint8))
            self.assertTrue(ok)
            (jd / "f0.jpg").write_bytes(buf.tobytes())
            kf = {"idx": 0, "t": 1.0, "frames": [{"path": "f0.jpg"}], "context": {},
                  "_box": [0.1, 0.2, 0.3, 0.3], "_box_b": [0.55, 0.2, 0.3, 0.3]}
            a = analyze.Analyzer(cfg, client=type("C", (), {"usage_log": []})(), job_dir=jd)
            raw = a._omni_frame_jpeg(kf, width=200)
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            # Green box A left border x=20, y=50 -> high G channel
            self.assertGreater(int(img[50, 20, 1]), 150)
            # Blue box B left border x=110, y=50 -> high B channel
            self.assertGreater(int(img[50, 110, 0]), 150)

    def test_dual_window_parse_retry_and_builder_schema(self):
        cfg = synthetic_cfg()
        cfg["llm"]["model"] = "qwen3.8-omni-flash-realtime"
        cfg["llm"]["api_key"] = "k"
        faces, asr = synthetic_job()
        kfs = [
            {"idx": 0, "t": 1.0, "why": "start", "frames": [{"path": "f0.jpg"}], "context": {}, "_box": [0.1, 0.1, 0.2, 0.2], "_box_b": [0.5, 0.1, 0.2, 0.2]},
            {"idx": 1, "t": 3.0, "why": "peak", "frames": [{"path": "f0.jpg"}], "context": {}, "_box": [0.1, 0.1, 0.2, 0.2], "_box_b": [0.5, 0.1, 0.2, 0.2]},
        ]
        # Verify prompts render cleanly
        self.assertIn("绿", prompts.omni_dual_batch_system())
        self.assertIn("B=", prompts.omni_dual_batch_user(kfs, 0.0, 4.0))

        payload_win = json.dumps({
            "scene": "双人连麦吐槽",
            "items": [
                {"t": 1.0, "A": {"quote": "哈哈", "face": "笑", "voice": "笑声", "weights": {"amused": 80, "calm": 20}, "drama": 60, "comment": "A笑了"},
                 "B": {"quote": "无语", "face": "撇嘴", "voice": "平", "weights": {"disdain": 70, "helpless": 30}, "drama": 55, "comment": "B无语"}},
                {"t": 3.0, "A": {"quote": "稳了", "face": "点头", "voice": "轻快", "weights": {"proud": 70, "calm": 30}, "drama": 50, "comment": "A得意"}},
            ],
        }, ensure_ascii=False)
        payload_retry = json.dumps({
            "scene": "双人连麦吐槽",
            "items": [
                {"t": 3.0, "A": {"quote": "稳了", "face": "点头", "voice": "轻快", "weights": {"proud": 70, "calm": 30}, "drama": 50, "comment": "A得意"},
                 "B": {"quote": "算了吧", "face": "叹气", "voice": "低沉", "weights": {"helpless": 80, "calm": 20}, "drama": 40, "comment": "B补跑成功"}},
            ],
        }, ensure_ascii=False)
        replies = [payload_win, payload_retry]

        class FakeClient:
            usage_log = []

            def chat(self, *args, **kwargs):
                return {"text": replies.pop(0), "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                        "model": "qwen3.8-omni-flash-realtime", "seconds": 1.0,
                        "realtime_asr": {"transcript": "哈哈", "language": "zh", "emotion": "happy"}}

        with tempfile.TemporaryDirectory() as d:
            jd = Path(d)
            ok, buf = cv2.imencode(".jpg", np.zeros((100, 100, 3), dtype=np.uint8))
            self.assertTrue(ok)
            (jd / "f0.jpg").write_bytes(buf.tobytes())
            a = analyze.Analyzer(cfg, client=FakeClient(), job_dir=jd)
            with um.patch("studio.probe.extract_audio_pcm", return_value=b"\x00\x00" * 1600):
                res_a, res_b = a.run_omni_dual_keyframes("v.mp4", kfs, faces)
        self.assertEqual(res_a[0]["comment"], "A笑了")
        self.assertEqual(res_b[0]["comment"], "B无语")
        self.assertEqual(res_b[1]["comment"], "B补跑成功")
        self.assertEqual(res_b[1]["audio_emotion"], "happy")
        self.assertEqual(a.errors, {})
        self.assertEqual(a.errors_b, {})

        emo = emotion_builder.build_dual(kfs, res_a, res_b, {"title": "双人", "chapters": [], "stage_labels": {}}, faces, cfg)
        self.assertTrue(emo["meta"]["dual"])
        self.assertEqual(len(emo["subjects"]), 2)
        self.assertEqual(emo["keyframes"], emo["subjects"][0]["keyframes"])
        self.assertNotEqual(emo["subjects"][0]["keyframes"][0]["scores"], emo["subjects"][1]["keyframes"][0]["scores"])


if __name__ == "__main__":
    unittest.main()
