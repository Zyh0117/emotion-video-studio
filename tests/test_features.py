import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helpers import synthetic_cfg  # noqa: E402
from studio import features  # noqa: E402
from studio.llm import prompts  # noqa: E402
from studio.llm.analyze import Analyzer, prev_summary  # noqa: E402
from studio.llm.client import LLMError  # noqa: E402

ANSWER = {"quote": "x", "weights": {"angry": 60, "calm": 40}, "drama": 50, "comment": "解说",
          "face": "无画面信息 · 推断一 · 推断二", "voice": "a · b · c", "buddy": "—"}


class FakeClient:
    def __init__(self, error=None, probe_text="橙色"):
        self.error, self.probe_text, self.calls = error, probe_text, []

    def chat(self, messages, images=None, max_tokens=1500, label=""):
        self.calls.append((label, messages, images))
        if self.error:
            raise LLMError(self.error)
        if label == "vision-probe":
            return {"text": self.probe_text}
        return {"text": json.dumps(ANSWER, ensure_ascii=False)}


def kf(t, **ctx):
    base = {"t": t, "shot": 0, "face_visible": True, "segment": {"start": t - 0.3, "end": t + 0.5, "text": "你不是，这是啥？"},
            "prev_line": "", "next_line": "", "words_near": [], "speech_rate_cps": 3.0, "audio_z": 1.2,
            "audio_z_peak_1s": 1.5, "motion_z": 0.4, "yaw": 0.1, "yaw_delta_1p5s": 0.0, "box_scale_delta_1p5s": 0.0, "events": []}
    base.update(ctx)
    return {"t": t, "idx": 0, "frames": [], "face_crop": None, "_box": None, "context": base}


class ProsodyTests(unittest.TestCase):
    def test_f0_tracks_sine_pitches(self):
        sr = 16000
        tt = np.arange(int(sr * 2.5)) / sr
        sig = np.where(tt < 1.0, np.sin(2 * np.pi * 200 * tt), np.where(tt < 1.5, 0.0, np.sin(2 * np.pi * 300 * tt))) * 0.3
        f0 = features.f0_series(sig.astype(np.float32), sr)
        first = [f for t, f in f0 if 0.2 <= t <= 0.8]
        silent = [f for t, f in f0 if 1.1 <= t <= 1.4]
        last = [f for t, f in f0 if 1.7 <= t <= 2.3]
        self.assertTrue(first and last)
        self.assertAlmostEqual(np.median(first), 200, delta=8)
        self.assertAlmostEqual(np.median(last), 300, delta=10)
        self.assertFalse(silent)

    def test_segment_prosody_fields(self):
        seg = {"start": 1.0, "end": 3.0, "text": "汤呢，汤呢，我的汤呢",
               "words": [{"word": "汤", "start": 1.1, "end": 1.2, "prob": 0.9}, {"word": "呢", "start": 1.3, "end": 1.5, "prob": 0.8},
                         {"word": "我", "start": 2.1, "end": 2.2, "prob": 0.4}, {"word": "的", "start": 2.3, "end": 2.4, "prob": 0.3},
                         {"word": "汤", "start": 2.5, "end": 2.6, "prob": 0.9}, {"word": "呢", "start": 2.7, "end": 2.9, "prob": 0.9}]}
        energy = [[0.5 * i / 10, 0.01 * (1.5 ** i)] for i in range(0, 60)]   # 0..3s, rising
        f0 = [[1.0 + 0.02 * i, 120.0 + 4 * i] for i in range(100)]          # rising pitch 120 -> 516
        p = features.segment_prosody(seg, energy, f0, 150.0, prev_end=0.4, next_start=4.0, duration=5.0)
        self.assertEqual(p["pause_before_s"], 0.6)
        self.assertEqual(p["pause_after_s"], 1.0)
        self.assertEqual(p["rate_cps"], 4.0)        # 8 chars / 2 s
        self.assertGreater(p["f0_slope_hz_s"], 0)
        self.assertGreater(p["f0_ratio"], 1.5)
        self.assertGreater(p["energy_slope_db_s"], 0)
        self.assertEqual(p["word_prob"], 0.7)
        self.assertEqual(p["low_conf_words"], ["我", "的"])
        self.assertGreater(p["rate_accel"], 1.0)
        # short utterances: no slopes or acceleration (they would be noise)
        q = features.segment_prosody({"start": 1.0, "end": 1.4, "text": "汤呢", "words": seg["words"]}, energy, f0, 150.0)
        self.assertIn("f0_ratio", q)
        self.assertNotIn("f0_slope_hz_s", q)
        self.assertNotIn("energy_slope_db_s", q)
        self.assertNotIn("rate_accel", q)
        self.assertEqual(q["rate_cps"], 5.0)

    def test_add_prosody_and_pitch_lookup(self):
        asr = {"segments": [{"start": 0.5, "end": 1.0, "text": "哎呦", "words": []},
                            {"start": 2.0, "end": 2.5, "text": "汤呢", "words": []}],
               "energy": [[0.05 * i, 0.1] for i in range(60)], "duration": 3.0}
        sr = 16000
        tt = np.arange(int(sr * 3)) / sr
        audio = (np.sin(2 * np.pi * 150 * tt) * 0.3).astype(np.float32)
        features.add_prosody(asr, audio, sr)
        self.assertIsNotNone(asr["f0_baseline"])
        self.assertTrue(asr["f0"])
        self.assertEqual([s["prosody"]["pause_before_s"] for s in asr["segments"]], [0.5, 1.0])
        self.assertIsNone(asr["segments"][1]["prosody"].get("pause_after_s"))
        self.assertAlmostEqual(features.pitch_ratio_at(asr, 1.0), 1.0, delta=0.1)
        self.assertIsNone(features.pitch_ratio_at(asr, 5.0))
        self.assertIsNone(features.pitch_ratio_at({"f0": [], "f0_baseline": None}, 1.0))

    def test_baseline_f0_prefers_speech_over_sfx(self):
        # Simulate 30 speech frames at 150 Hz and 100 high-pitched game SFX frames at 320 Hz.
        f0 = [[1.0 + i * 0.02, 150.0] for i in range(30)] + [[5.0 + i * 0.02, 320.0] for i in range(100)]
        segs = [{"start": 1.0, "end": 2.0}]
        self.assertAlmostEqual(features.baseline_f0(f0, segs), 150.0, delta=1.0)
        self.assertAlmostEqual(features.baseline_f0(f0), 320.0, delta=1.0)
        # Non-speech pitch lookup returns None when speech segments are present.
        asr = {"f0": f0, "f0_baseline": 150.0, "segments": segs}
        self.assertAlmostEqual(features.pitch_ratio_at(asr, 1.2), 1.0, delta=0.05)
        self.assertIsNone(features.pitch_ratio_at(asr, 6.0))


class LanguageAndRanksTests(unittest.TestCase):
    def test_linguistic_tags(self):
        self.assertIn("疑问句", features.linguistic_tags("你不是，汤可以少，这是啥？拌面呐？"))
        self.assertIn("反驳/否定", features.linguistic_tags("不是，不对，你说我告诉汤少点"))
        tags = features.linguistic_tags("哎呦我的妈呀老铁们")
        self.assertIn("感叹/语气词", tags)
        self.assertIn("称呼观众", tags)
        self.assertIn("粗口", features.linguistic_tags("卧槽这也太离谱了"))
        self.assertIn("重复前文", features.linguistic_tags("汤少更能体现出这泡面", ["汤少更能体现出这泡面做的成不成功"]))
        self.assertNotIn("重复前文", features.linguistic_tags("汤少更能体现出这泡面", ["完全没有关系的一句话"]))
        self.assertEqual(features.linguistic_tags(""), [])

    def test_add_ranks(self):
        kfs = [kf(1.0, audio_z_peak_1s=0.5, motion_z=2.0, expr_intensity=0.9, prosody={"f0_ratio": 0.9}),
               kf(2.0, audio_z_peak_1s=2.5, motion_z=0.1, expr_intensity=0.2, prosody={"f0_ratio": 1.4}),
               kf(3.0, audio_z_peak_1s=1.0, motion_z=None, expr_intensity=None, prosody=None)]
        features.add_ranks(kfs)
        self.assertEqual(kfs[1]["context"]["ranks"]["loudness"], [1, 3])
        self.assertEqual(kfs[0]["context"]["ranks"]["motion"], [1, 3])
        self.assertEqual(kfs[0]["context"]["ranks"]["expression"], [1, 3])
        self.assertEqual(kfs[1]["context"]["ranks"]["pitch"], [1, 3])
        self.assertNotIn("motion", kfs[2]["context"]["ranks"])
        self.assertNotIn("expression", kfs[2]["context"]["ranks"])
        self.assertEqual(kfs[2]["context"]["ranks"]["loudness"], [2, 3])


class ExpressionHelpersTests(unittest.TestCase):
    def test_expression_at_and_summary(self):
        series = [[1.0, [0.5, 0.3, 0.1, 0.05, 0.05, 0, 0, 0]], [1.3, [0.7, 0.1, 0.1, 0.1, 0, 0, 0, 0]]]
        probs = features.expression_at(series, 1.1)
        self.assertAlmostEqual(probs[0], 0.6)
        self.assertIsNone(features.expression_at(series, 3.0))
        s = features.expression_summary(probs)
        self.assertEqual(s["intensity"], 0.4)
        self.assertTrue(s["top"].startswith("中性 60%"))
        self.assertIsNone(features.expression_summary(None))

    def test_recognizer_if_model_present(self):
        try:
            rec = features.load_expression_model()
        except Exception:
            self.skipTest("FER+ model unavailable")
        if rec is None:
            self.skipTest("FER+ model unavailable")
        img = np.full((480, 640, 3), 128, dtype=np.uint8)
        p = rec.predict(img, [0.4, 0.3, 0.2, 0.3])
        self.assertEqual(len(p), 8)
        self.assertAlmostEqual(float(p.sum()), 1.0, delta=0.05)
        self.assertIsNone(rec.predict(img, [0.98, 0.98, 0.02, 0.02]))   # box clipped out of the frame


class VisionProbeTests(unittest.TestCase):
    def test_probe_image_and_answer(self):
        data = features.probe_image_bytes()
        self.assertTrue(data[:8] == b"\x89PNG\r\n\x1a\n")
        self.assertTrue(features.probe_answer_sees_color("橙色"))
        self.assertTrue(features.probe_answer_sees_color("Orange"))
        self.assertFalse(features.probe_answer_sees_color("抱歉，我无法查看图片"))
        self.assertFalse(features.probe_answer_sees_color(""))

    def _analyzer(self, mode, client):
        cfg = synthetic_cfg()
        cfg["llm"]["images"] = mode
        cfg["llm"]["concurrency"] = 3
        return Analyzer(cfg, client=client), cfg

    def test_mode_off_is_sequential_with_prev_chain(self):
        client = FakeClient()
        an, cfg = self._analyzer("off", client)
        kfs = [kf(1.0), kf(2.0), kf(3.0)]
        results = an.run_keyframes(kfs, {"title": "T", "summary": "S", "chapters": []})
        self.assertEqual([r["scores"]["angry"] for r in results], [60, 60, 60])
        self.assertEqual([c[0] for c in client.calls], ["kf00", "kf01", "kf02"])
        self.assertTrue(all(c[2] == [] for c in client.calls))
        self.assertIn("无画面信息", client.calls[0][1][0]["content"])
        self.assertIn("不支持图片", client.calls[0][1][1]["content"])
        self.assertNotIn("【上一时刻", client.calls[0][1][1]["content"])
        self.assertIn("【上一时刻（1.00s）的判定】恼火 60%", client.calls[1][1][1]["content"])
        self.assertEqual(an.vision_label, "text")

    def test_mode_on_never_probes(self):
        client = FakeClient()
        an, _ = self._analyzer("on", client)
        self.assertTrue(an.supports_images())
        self.assertEqual(client.calls, [])

    def test_auto_probe_detects_vision(self):
        client = FakeClient(probe_text="这是橙色。")
        an, _ = self._analyzer("auto", client)
        self.assertTrue(an.supports_images())
        self.assertEqual(client.calls[0][0], "vision-probe")
        self.assertEqual(len(client.calls[0][2]), 1)
        self.assertEqual(an.vision_label, "images")

    def test_auto_probe_text_only_model(self):
        client = FakeClient(probe_text="我是一个文本模型，无法查看图片。")
        an, _ = self._analyzer("auto", client)
        self.assertFalse(an.supports_images())
        self.assertIn("没看到图片", an.vision_note)

    def test_auto_probe_http_400_means_no_vision(self):
        client = FakeClient(error="HTTP 400: invalid content type image_url")
        an, _ = self._analyzer("auto", client)
        self.assertFalse(an.supports_images())
        self.assertTrue(an.vision_note.startswith("HTTP 400"))

    def test_auto_probe_network_error_does_not_downgrade(self):
        client = FakeClient(error="调用失败（已重试 3 次）：timed out")
        an, _ = self._analyzer("auto", client)
        self.assertTrue(an.supports_images())
        self.assertTrue(an.vision_note)

    def test_prev_summary(self):
        self.assertIsNone(prev_summary(None, 1.0))
        s = prev_summary({"scores": {"angry": 38, "annoyed": 24, "calm": 38}, "drama": 78, "comment": "c"}, 27.1)
        self.assertEqual(s["t"], 27.1)
        self.assertTrue(s["top"].startswith("恼火 38%"))
        self.assertIn("78", str(s["drama"]))


class ExpressionCacheTests(unittest.TestCase):
    def test_reselecting_same_person_reuses_the_pass(self):
        from studio import keyframes, pipeline

        cfg = synthetic_cfg()
        faces = {"duration": 10.0, "outro_start": 9.0, "cuts": [], "freeze_runs": [], "shots": [{"start": 0, "end": 10}]}
        track = {"samples": [[0.0, [0.4, 0.2, 0.2, 0.3], 0.0]], "motion": [], "subject": {"tracks": [3]},
                 "duration": 10.0, "outro_start": 9.0}
        asr = {"segments": [], "energy": []}

        class Job:
            video = "v.mp4"
            dir = "."

            def __init__(self):
                self.store = {}

            def load(self, n, d=None):
                return self.store.get(n, d)

            def save(self, n, d, compact=False):
                self.store[n] = d

        calls, saved = [], {n: getattr(keyframes, n) for n in ("pack_context", "save_keyframes", "write_filmstrip")}
        orig_pass, orig_meta = features.expression_pass, pipeline.probe.video_meta
        series = [[0.5, [0.9, 0.05, 0.05, 0, 0, 0, 0, 0]]]
        features.expression_pass = lambda *a, **k: calls.append(1) or series
        pipeline.probe.video_meta = lambda p: {"fps": 30.0, "n_frames": 300, "duration": 10.0}
        keyframes.pack_context = lambda video, d, kfs, *a, **k: kfs
        keyframes.save_keyframes = keyframes.write_filmstrip = lambda *a, **k: None
        try:
            job = Job()
            pipeline.plan_keyframes(job, faces, track, asr, cfg)
            self.assertEqual((len(calls), track["expr"]), (1, series))
            other = {**track, "expr": None}
            pipeline.plan_keyframes(job, faces, other, asr, cfg)          # same person again: no second pass
            self.assertEqual((len(calls), other["expr"]), (1, series))
            someone = {**track, "expr": None, "subject": {"tracks": [4]}}
            pipeline.plan_keyframes(job, faces, someone, asr, cfg)        # somebody else: compute
            self.assertEqual(len(calls), 2)
            self.assertEqual(job.store["track.json"]["expr"], series)

            # Cancelled pass aborts early and does not overwrite track.json
            features.expression_pass = lambda *a, **k: None
            cancelled = {**track, "expr": None, "subject": {"tracks": [9]}}
            res = pipeline.plan_keyframes(job, faces, cancelled, asr, cfg, should_stop=lambda: True)
            self.assertIsNone(res)
            self.assertEqual(job.store["track.json"]["subject"]["tracks"], [4])
        finally:
            features.expression_pass, pipeline.probe.video_meta = orig_pass, orig_meta
            for n, fn in saved.items():
                setattr(keyframes, n, fn)

    def test_expression_recognizer_thread_safe(self):
        import threading
        rec = features.load_expression_model()
        if rec is None:
            self.skipTest("FER+ model not present")
        frame = np.full((120, 120, 3), 128, dtype=np.uint8)
        errs = []
        outs = []

        def worker():
            try:
                for _ in range(25):
                    p = rec.predict(frame, [0.2, 0.2, 0.5, 0.5])
                    if p is None or abs(float(p.sum()) - 1.0) > 1e-3:
                        errs.append(f"bad output: {p}")
                    else:
                        outs.append(len(p))
            except Exception as exc:  # noqa: BLE001
                errs.append(repr(exc))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errs, [])
        self.assertEqual(len(outs), 100)


class PromptCueTests(unittest.TestCase):
    def test_text_mode_prompt_contains_cues_and_prev(self):
        k = kf(37.3, expr={"top": "惊讶 76% · 中性 21%", "intensity": 0.79, "probs": {}}, expr_intensity=0.79,
               prosody={"f0_ratio": 1.12, "energy_slope_db_s": 3.2, "pause_before_s": 0.6, "word_prob": 0.7, "low_conf_words": ["卡特"]},
               pitch_ratio=1.2, lang=["疑问句", "粗口"], ranks={"loudness": [1, 24]})
        text = prompts.keyframe_user(k, {"title": "T", "summary": "S", "chapters": []}, has_images=False,
                                     prev={"t": 36.1, "top": "愤怒 30%", "drama": 80, "comment": "上一句"})
        self.assertIn("不支持图片输入", text)
        self.assertIn("表情识别", text)
        self.assertIn("惊讶 76%", text)
        self.assertIn("音高为本人基线的 1.12 倍", text)
        self.assertIn("音量斜率 +3.2 dB/s", text)
        self.assertIn("可疑词：卡特", text)
        self.assertIn("语言线索：疑问句、粗口", text)
        self.assertIn("音量第 1/24", text)
        self.assertIn("【上一时刻（36.10s）的判定】愤怒 30%", text)
        self.assertNotIn("{", text)

    def test_image_mode_prompt(self):
        k = kf(5.0, expr=None, prosody=None, pitch_ratio=None, lang=[])
        text = prompts.keyframe_user(k, {"title": "T", "summary": "S", "chapters": []})
        self.assertIn("共 0 张", text)
        self.assertNotIn("不支持图片输入", text)
        self.assertIn("【本地补充线索】无", text)
        self.assertNotIn("【上一时刻", text)
        self.assertNotIn("无画面信息", prompts.keyframe_system(True))
        self.assertIn("无画面信息", prompts.keyframe_system(False))


if __name__ == "__main__":
    unittest.main()
