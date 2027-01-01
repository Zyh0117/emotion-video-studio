import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helpers import synthetic_cfg, synthetic_job  # noqa: E402
from studio import config, emotion_builder, keyframes, render, tracking  # noqa: E402
from studio.llm.analyze import OUTRO_WEIGHTS  # noqa: E402


class MatchBoxTests(unittest.TestCase):
    dets = [[0.50, 0.40, 0.20, 0.30, 0.9, 0.0, 0], [0.10, 0.30, 0.08, 0.12, 0.8, 0.0, 1]]

    def test_iou_hit(self):
        det, how = tracking.match_box(self.dets, [0.42, 0.28, 0.18, 0.26])
        self.assertEqual((det[6], how), (0, "iou"))

    def test_upper_body_hit(self):
        det, how = tracking.match_box(self.dets, [0.0, 0.0, 1.0, 1.0])  # whole frame: face centre inside, IoU < 0.1
        self.assertEqual((det[6], how), (0, "inside"))

    def test_miss(self):
        det, how = tracking.match_box(self.dets, [0.80, 0.80, 0.15, 0.15])
        self.assertIsNone(det)
        self.assertIsNone(how)

    def test_no_detections(self):
        self.assertIsNone(tracking.match_box([], [0, 0, 1, 1])[0])


class CutsFreezeOutroTests(unittest.TestCase):
    def test_cuts_and_freezes(self):
        diffs = [(i / 10, 1.0) for i in range(200)]   # ordinary motion sits above the freeze threshold
        diffs[60] = (6.0, 40.0)          # a cut
        for i in range(90, 100):         # a 1 s freeze
            diffs[i] = (i / 10, 0.0)
        cuts, freezes, thr = tracking.detect_cuts_freezes(diffs, 20.0, synthetic_cfg()["cuts"])
        self.assertEqual(cuts, [6.0])
        self.assertEqual(freezes, [[9.0, 10.0]])
        self.assertGreaterEqual(thr, 18.0)

    def test_freeze_runs_not_merged_across_cut(self):
        diffs = [(i / 10, 0.0) for i in range(200)]
        diffs[100] = (10.0, 50.0)
        cuts, freezes, _ = tracking.detect_cuts_freezes(diffs, 20.0, synthetic_cfg()["cuts"])
        self.assertEqual(cuts, [10.0])
        self.assertEqual(len(freezes), 2)

    def test_outro_after_last_cut_without_faces(self):
        present = [(i / 10, True) for i in range(100)] + [(i / 10, False) for i in range(100, 150)]
        self.assertEqual(tracking.detect_outro([10.0], present, [], 15.0), 10.0)
        self.assertEqual(tracking.detect_outro([5.0, 10.0], present, [], 15.0), 10.0)  # earliest cut with no faces after
        self.assertEqual(tracking.detect_outro([5.0], present, [], 15.0), 15.0)       # faces continue after that cut
        # frozen tail without faces counts as an outro even without a cut
        self.assertEqual(tracking.detect_outro([], [(i / 10, i < 100) for i in range(150)], [[10.0, 15.0]], 15.0), 9.95)  # last face 9.9 + 0.05
        self.assertEqual(tracking.detect_outro([], [(i / 10, True) for i in range(100)], [], 10.0), 10.0)


class SubjectTrackTests(unittest.TestCase):
    def setUp(self):
        self.faces, self.asr = synthetic_job()
        self.cfg = synthetic_cfg()

    def test_track_schema_and_interpolation(self):
        track = tracking.build_subject_track(self.faces, [0, 1], self.cfg)
        for key in ("video", "width", "height", "fps", "duration", "cuts", "freeze_runs", "outro_start", "samples"):
            self.assertIn(key, track)
        valid = [s for s in track["samples"] if s[1]]
        times = [s[0] for s in valid]
        self.assertTrue(all(t < self.faces["outro_start"] for t in times))          # nothing after the outro
        # the 0.4 s gap at 5.0–5.4 is bridged (<= 0.6 s hold), the cut at 6.0 is respected (no jump across it)
        self.assertTrue(any(4.95 <= t <= 5.45 for t in times))
        self.assertEqual(len(track["motion"]), len(track["samples"]))
        for s in valid:
            x, y, w, h = s[1]
            self.assertTrue(0 <= x and 0 <= y and x + w <= 1.0001 and y + h <= 1.0001)

    def test_box_padded_around_face(self):
        track = tracking.build_subject_track(self.faces, [0, 1], self.cfg)
        s = next(s for s in track["samples"] if s[1])
        x, y, w, h = s[1]
        self.assertGreater(w, 0.2 * 1.3)
        self.assertGreater(h, 0.3 * 1.2)

    def test_empty_selection_gives_hidden_track(self):
        track = tracking.build_subject_track(self.faces, [], self.cfg)
        self.assertTrue(all(s[1] is None for s in track["samples"]))


class KeyframeTests(unittest.TestCase):
    def setUp(self):
        self.faces, self.asr = synthetic_job()
        self.cfg = synthetic_cfg()
        self.track = tracking.build_subject_track(self.faces, [0, 1], self.cfg)

    def test_budget_gap_and_forced_moments(self):
        kfs = keyframes.select_keyframes(self.faces, self.track, self.asr, self.cfg)
        ts = [k["t"] for k in kfs]
        self.assertLessEqual(len(kfs), self.cfg["keyframes"]["budget"])
        self.assertGreaterEqual(len(kfs), 3)
        self.assertEqual(ts, sorted(ts))
        self.assertTrue(all(b - a >= self.cfg["keyframes"]["min_gap"] - 1e-6 for a, b in zip(ts, ts[1:])))
        self.assertTrue(all(t < self.faces["outro_start"] for t in ts))
        whys = {k["why"] for k in kfs}
        self.assertIn("start", whys)
        self.assertIn("cut", whys)
        self.assertTrue(any(abs(k["t"] - 6.15) < 1e-6 for k in kfs if k["why"] == "cut"))
        self.assertFalse(any(9.3 < k["t"] < 10.0 for k in kfs if k["why"] == "peak"))  # no peaks inside the freeze
        self.assertEqual([k["idx"] for k in kfs], list(range(len(kfs))))

    def test_many_cuts_do_not_starve_speech_peaks(self):
        faces, asr = synthetic_job()
        # Simulate a 200 s esports reaction clip with 20 rapid cuts and dense speech.
        faces["duration"] = 200.0
        faces["outro_start"] = 200.0
        faces["cuts"] = [10.0 * i + 2.0 for i in range(1, 20)]
        faces["freeze_runs"] = []
        faces["shots"] = [{"start": a, "end": b} for a, b in zip([0.0] + faces["cuts"], faces["cuts"] + [200.0])]
        asr["segments"] = [{"start": 5.0 * i, "end": 5.0 * i + 3.0, "text": f"解说第{i}句", "words": []} for i in range(39)]
        asr["energy"] = [[i * 0.5, 0.2 if i % 4 else 0.9] for i in range(400)]
        cfg = synthetic_cfg()
        cfg["keyframes"]["budget"] = 30
        cfg["keyframes"]["per_seconds"] = 2.0
        track = {"duration": 200.0, "outro_start": 200.0, "cuts": faces["cuts"], "motion": [],
                 "samples": [[i * 0.5, [0.3, 0.2, 0.3, 0.3], 0.0] for i in range(400)]}
        kfs = keyframes.select_keyframes(faces, track, asr, cfg)
        n_cuts = sum(1 for k in kfs if k["why"] == "cut")
        n_peaks = sum(1 for k in kfs if k["why"] == "peak")
        self.assertLessEqual(len(kfs), 30)
        self.assertLessEqual(n_cuts, 9)
        self.assertGreaterEqual(n_peaks, 15)

    def test_no_transcript_still_works(self):
        empty = {**self.asr, "segments": [], "text": "", "energy": []}
        kfs = keyframes.select_keyframes(self.faces, self.track, empty, self.cfg)
        self.assertTrue(kfs)

    def test_sample_track(self):
        box, yaw = keyframes.sample_track(self.track, 2.0)
        self.assertEqual(len(box), 4)
        self.assertIsNone(keyframes.sample_track(self.track, 10.5))


class BuilderTests(unittest.TestCase):
    def test_build_schema_and_fallbacks(self):
        faces, asr = synthetic_job()
        cfg = synthetic_cfg()
        track = tracking.build_subject_track(faces, [0, 1], cfg)
        kfs = keyframes.select_keyframes(faces, track, asr, cfg)
        good = {"scores": emotion_builder.dimensions.normalize_100({"angry": 60, "annoyed": 40}), "drama": 50,
                "comment": "明显不爽", "quote": "水太多了", "face": "a", "voice": "b", "buddy": "c"}
        results = [None] + [good] * (len(kfs) - 1)         # first call failed
        info = {"title": "T", "subtitle": "S", "author": "A", "summary": "x",
                "chapters": [{"t": 0.0, "label": "开场", "tag": ""}], "stage_labels": {"cut": "c", "freeze": "f", "outro": "o"}}
        emo = emotion_builder.build(kfs, results, info, faces, cfg, meta={"model": "m"})
        self.assertEqual(emo["title"], "T")
        self.assertEqual(emo["sourceNote"], "A · 12.0 秒 · 640×360")
        self.assertEqual(len(emo["dimensions"]), len(emotion_builder.dimensions.DIMENSIONS))
        self.assertEqual(emo["stageLabels"], {"cut": "c", "freeze": "f", "outro": "o"})
        self.assertEqual(emo["meta"]["low_confidence"], 1)
        self.assertTrue(emo["keyframes"][0]["low_confidence"])
        self.assertIn("（推断）", emo["keyframes"][0]["comment"])
        self.assertTrue(emo["keyframes"][-1]["outro"])
        self.assertEqual(emo["keyframes"][-1]["scores"], emotion_builder.dimensions.normalize_100(OUTRO_WEIGHTS))
        for kf in emo["keyframes"]:
            self.assertEqual(sum(kf["scores"].values()), 100)
            self.assertIn("valence", kf)
            self.assertIn("arousal", kf)


class RenderTests(unittest.TestCase):
    def test_placeholders_replaced_and_escaped(self):
        faces, asr = synthetic_job()
        cfg = synthetic_cfg()
        track = tracking.build_subject_track(faces, [0, 1], cfg)
        kfs = keyframes.select_keyframes(faces, track, asr, cfg)
        emo = emotion_builder.build(kfs, [{"scores": {"calm": 100}, "comment": "<script>alert(1)</script>"}] * len(kfs),
                                     {"title": "<b>标题</b>", "chapters": [{"t": 0, "label": "<i>章</i>", "tag": ""}], "stage_labels": {}},
                                     faces, cfg)
        with tempfile.TemporaryDirectory() as d:
            out = render.build_html(d, d, "我的 视频&1.mp4", emotion=emo, track=track)
            html = out.read_text(encoding="utf-8")
        self.assertNotIn("/*__", html)
        self.assertNotIn("__VIDEO_", html)
        self.assertIn('src="%E6%88%91%E7%9A%84%20%E8%A7%86%E9%A2%91%261.mp4"', html)
        self.assertIn("我的 视频&amp;1.mp4", html)
        self.assertNotIn("</script>{", html)   # JSON payload can never close the script tag
        self.assertIn('"title":"<b>标题</b>"', html)


class ConfigTests(unittest.TestCase):
    def test_redact_and_mask(self):
        cfg = synthetic_cfg()
        cfg["llm"]["api_key"] = "abcdef1234567890zz"
        r = config.redact(cfg)
        self.assertNotIn("abcdef1234567890zz", json.dumps(r))
        self.assertTrue(r["llm"]["api_key"].startswith("abc") and r["llm"]["api_key"].endswith("90zz"))
        self.assertTrue(config.has_key(cfg))
        self.assertFalse(config.has_key(synthetic_cfg()))

    def test_presets_have_no_key(self):
        self.assertNotIn("api_key", json.dumps(config.PRESETS))


class AsrSkipAndEvalTests(unittest.TestCase):
    def test_should_skip_whisper(self):
        from studio import asr

        cfg = synthetic_cfg()
        cfg["asr"]["provider"] = "skip"
        self.assertTrue(asr._should_skip_whisper(cfg))

        cfg["asr"]["provider"] = "auto"
        cfg["llm"]["model"] = "qwen3.8-omni-flash-realtime"
        cfg["llm"]["audio_mode"] = "auto"
        self.assertTrue(asr._should_skip_whisper(cfg))

        cfg["llm"]["audio_mode"] = "off"
        self.assertFalse(asr._should_skip_whisper(cfg))

        cfg["llm"]["model"] = "glm-4.6v"
        cfg["llm"]["audio_mode"] = "auto"
        self.assertFalse(asr._should_skip_whisper(cfg))

        cfg["asr"]["provider"] = "local"
        cfg["llm"]["model"] = "qwen3.8-omni-flash"
        self.assertFalse(asr._should_skip_whisper(cfg))

    def test_eval_metrics_swaps_group_and_lag(self):
        from studio import eval as ev

        ref = {
            "chapters": [{"t": 0.0, "label": "a"}],
            "keyframes": [
                {"t": 0.0, "scores": {"calm": 100}, "drama": 10, "valence": 0.05},
                {"t": 2.0, "scores": {"hype": 100}, "drama": 90, "valence": 0.85},
                {"t": 4.0, "scores": {"amused": 100}, "drama": 60, "valence": 0.68},
            ],
        }
        auto = {
            "chapters": [{"t": 0.2, "label": "a"}],
            "keyframes": [
                {"t": 0.0, "scores": {"calm": 100}, "drama": 15, "valence": 0.05},
                {"t": 2.5, "scores": {"outburst": 100}, "drama": 85, "valence": -0.84},
                {"t": 4.0, "scores": {"proud": 100}, "drama": 55, "valence": 0.74},
            ],
        }
        rep = ev.compare(auto, ref)
        self.assertEqual(rep["top1_hits"], 1)
        self.assertEqual(rep["group_hits"], 2)  # calm==calm, amused/proud both happy
        self.assertEqual(rep["hype_outburst_swaps"], 1)
        self.assertAlmostEqual(rep["avg_shift_lag_s"], 0.25, places=2)  # |2.5-2.0|=0.5, |4.0-4.0|=0.0 -> 0.25
        self.assertGreater(rep["valence_mae"], 0.3)
        self.assertEqual(len(rep["confusion_pairs"]), 2)


class ClientBodyTests(unittest.TestCase):
    def test_openai_and_anthropic_payloads(self):
        from studio.llm.client import Client

        c = Client(synthetic_cfg())
        c.protocol, c.base_url, c.model, c.api_key = "openai", "https://x/v1", "glm-4.6v", "k"
        body = c._body([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [b"\xff\xd8jpg"], 10)
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertEqual(body["messages"][1]["content"][1]["type"], "image_url")
        self.assertEqual(body["thinking"], {"type": "disabled"})  # glm models skip chain-of-thought
        c.protocol = "anthropic"
        body = c._body([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], [b"\xff\xd8jpg"], 10)
        self.assertEqual(body["system"], "s")
        self.assertEqual(body["messages"][0]["content"][0]["type"], "image")
        self.assertEqual(c._headers()["x-api-key"], "k")

        # Multi-turn repair must preserve the assistant message and keep images on the first user turn only.
        c.protocol = "openai"
        repair = [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"},
                  {"role": "assistant", "content": "{bad"}, {"role": "user", "content": "fix"}]
        rb = c._body(repair, [b"\xff\xd8jpg"], 10)
        self.assertEqual([m["role"] for m in rb["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(rb["messages"][2]["content"], "{bad")
        self.assertEqual(rb["messages"][3]["content"], "fix")


class UnicodeImageIOTests(unittest.TestCase):
    def test_write_and_read_non_ascii_path(self):
        import numpy as np
        from studio import probe

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "抖音中文目录" / "图_01.jpg"
            img = np.full((32, 48, 3), 120, dtype=np.uint8)
            probe.write_image(p, img, quality=90)
            self.assertTrue(p.is_file())
            got = probe.read_image(p)
            self.assertIsNotNone(got)
            self.assertEqual(got.shape, (32, 48, 3))

    def test_chinese_job_id_matches_safe_id(self):
        from urllib.parse import unquote
        from studio.webui import server

        encoded = "/api/jobs/%E6%8A%96%E9%9F%B320261228-316303"
        parts = [unquote(p) for p in encoded.split("/") if p]
        self.assertEqual(parts[2], "抖音20261228-316303")
        self.assertRegex(parts[2], server.SAFE_ID)


if __name__ == "__main__":
    unittest.main()
