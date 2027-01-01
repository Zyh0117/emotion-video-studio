"""LLM client against a local mock HTTP server: both protocols, retries, repair path, error bodies."""
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from helpers import synthetic_cfg, synthetic_job  # noqa: E402
from studio.llm import analyze  # noqa: E402
from studio.llm.client import Client, LLMError  # noqa: E402


class _Mock(BaseHTTPRequestHandler):
    """Scripted responses: a list of (status, body) consumed in order; last one repeats."""
    script = []
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        _Mock.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "xkey": self.headers.get("x-api-key"), "body": body})
        status, payload = _Mock.script.pop(0) if len(_Mock.script) > 1 else _Mock.script[0]
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _openai(text):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "model": "m"}


def _anthropic(text):
    return {"content": [{"type": "text", "text": text}], "usage": {"input_tokens": 10, "output_tokens": 5}, "model": "m"}


class ClientHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), _Mock)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        _Mock.script, _Mock.seen = [], []
        self.cfg = synthetic_cfg()
        self.cfg["llm"].update(base_url=f"http://127.0.0.1:{self.port}/v1", model="glm-x", api_key="secret-key", max_retries=2)

    def client(self, **kw):
        c = Client(self.cfg)
        for k, v in kw.items():
            setattr(c, k, v)
        return c

    def test_openai_wire_format_and_images(self):
        _Mock.script = [(200, _openai('{"a": 1}'))]
        res = self.client().chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], images=[b"\xff"], max_tokens=5)
        sent = _Mock.seen[0]
        self.assertEqual(sent["path"], "/v1/chat/completions")
        self.assertEqual(sent["auth"], "Bearer secret-key")
        self.assertEqual(sent["body"]["messages"][1]["content"][1]["image_url"]["url"][:30], "data:image/jpeg;base64,/w==")
        self.assertEqual(sent["body"]["thinking"], {"type": "disabled"})
        self.assertEqual(res["usage"]["prompt_tokens"], 10)
        self.assertEqual(res["text"], '{"a": 1}')

    def test_anthropic_wire_format(self):
        _Mock.script = [(200, _anthropic("ok"))]
        # anthropic protocol: base_url is the endpoint root, the client appends /v1/messages
        res = self.client(protocol="anthropic", base_url=f"http://127.0.0.1:{self.port}").chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}], images=[b"\xff"])
        sent = _Mock.seen[0]
        self.assertEqual(sent["path"], "/v1/messages")
        self.assertEqual(sent["xkey"], "secret-key")
        self.assertEqual(sent["body"]["system"], "sys")
        self.assertEqual(sent["body"]["messages"][0]["content"][0]["type"], "image")
        self.assertEqual(res["text"], "ok")

    def test_retry_on_429_then_success(self):
        _Mock.script = [(429, {"error": "slow down"}), (200, _openai("done"))]
        res = self.client().chat([{"role": "user", "content": "u"}])
        self.assertEqual(res["text"], "done")
        self.assertEqual(len(_Mock.seen), 2)

    def _fast(self, c):
        real = time.sleep
        c._sleep = lambda d: real(min(d, 0.01))   # keep the backoff curve, skip the waiting
        c._note_rate_limit = lambda d: Client._note_rate_limit(c, min(d, 0.02))
        return c

    def test_429_gets_its_own_retry_budget(self):
        _Mock.script = [(429, {"error": {"code": 1305}})] * 4 + [(200, _openai("done"))]
        c = self._fast(self.client())                 # max_retries=2 would have given up after 3 attempts
        self.assertEqual(c.chat([{"role": "user", "content": "u"}])["text"], "done")
        self.assertEqual(len(_Mock.seen), 5)
        self.assertTrue(c.serialize)                  # two throttles: requests are serialised from now on
        self.assertEqual(c.rate_hits, 4)

    def test_429_gives_up_with_rate_limit_message(self):
        _Mock.script = [(429, {"error": {"code": 1302}})]
        c = self._fast(self.client())
        c.rate_retries = 2
        with self.assertRaisesRegex(LLMError, "接口限流 HTTP 429"):
            c.chat([{"role": "user", "content": "u"}])
        self.assertEqual(len(_Mock.seen), 3)

    def test_cooldown_holds_callers_and_passes(self):
        c = self._fast(self.client())
        Client._note_rate_limit(c, 0.15)
        self.assertFalse(c.serialize)
        t0 = time.time()
        c._wait_turn()
        self.assertGreaterEqual(time.time() - t0, 0.1)
        Client._note_rate_limit(c, 0.0)
        self.assertTrue(c.serialize)

    def test_non_json_then_retry(self):
        _Mock.script = [(200, b"<html>oops</html>"), (200, _openai("done"))]
        self.assertEqual(self.client().chat([{"role": "user", "content": "u"}])["text"], "done")

    def test_http_400_fails_fast_with_redacted_key(self):
        _Mock.script = [(400, {"error": {"message": "bad model secret-key"}})]
        with self.assertRaises(LLMError) as ctx:
            self.client().chat([{"role": "user", "content": "u"}])
        self.assertIn("HTTP 400", str(ctx.exception))
        self.assertNotIn("secret-key", str(ctx.exception))
        self.assertEqual(len(_Mock.seen), 1)

    def test_error_wrapped_in_200(self):
        _Mock.script = [(200, {"code": 1005, "msg": "Insufficient balance"})]
        with self.assertRaisesRegex(LLMError, "Insufficient balance"):
            self.client().chat([{"role": "user", "content": "u"}])

    def test_retries_exhausted(self):
        _Mock.script = [(503, {"error": "down"})]
        with self.assertRaisesRegex(LLMError, "已重试 2 次"):
            self.client().chat([{"role": "user", "content": "u"}])
        self.assertEqual(len(_Mock.seen), 3)

    def test_missing_key_or_url(self):
        with self.assertRaisesRegex(LLMError, "API 地址或模型名"):
            self.client(base_url="").chat([{"role": "user", "content": "u"}])

    def test_cancel_interrupts_retry_sleep_and_emits_events(self):
        from studio.llm.client import CancelledError
        _Mock.script = [(429, {"error": "slow down"})]
        stop_flag = {"v": False}
        events = []
        c = self.client()
        c.should_stop = lambda: stop_flag["v"]
        def fake_sleep(d):
            stop_flag["v"] = True
        c._sleep = fake_sleep
        c.on_event = events.append
        with self.assertRaises(CancelledError):
            c.chat([{"role": "user", "content": "u"}], label="kf00")
        self.assertTrue(any("429" in e for e in events))

    def test_calc_overall_progress(self):
        from studio.webui.server import _calc_overall
        self.assertEqual(_calc_overall({}, "analyzing"), 0)
        self.assertEqual(_calc_overall({"faces": {"frac": 1.0}, "asr": {"frac": 1.0}}, "awaiting_selection"), 40)
        self.assertEqual(_calc_overall({}, "done"), 100)
        with self.assertRaisesRegex(LLMError, "API Key"):
            self.client(api_key="").chat([{"role": "user", "content": "u"}])

    def test_test_connection(self):
        _Mock.script = [(200, _openai("收到"))]
        r = self.client().test()
        self.assertTrue(r["ok"])
        self.assertEqual(r["reply"], "收到")


class AnalyzerRepairTests(unittest.TestCase):
    """Repair path: garbage -> repair request -> JSON; then fallback without images."""

    class FakeClient:
        def __init__(self, replies):
            self.replies = list(replies)
            self.calls = []
            self.usage_log = []

        def chat(self, messages, images=None, max_tokens=1500, label=""):
            self.calls.append({"label": label, "n_images": len(images or []), "repair": any(m["role"] == "assistant" for m in messages)})
            text = self.replies.pop(0)
            return {"text": text, "usage": {}, "model": "m", "seconds": 0.1}

    def test_one_keyframe_repairs_then_degrades(self):
        a = analyze.Analyzer(synthetic_cfg(), client=self.FakeClient(["不是json", '```json\n{"weights": {"angry": 70, "annoyed": 30}, "quote": "q", "comment": "c"}\n```']))
        kf = {"idx": 0, "t": 2.0, "context": {"t": 2.0, "shot": 0, "segment": {"start": 1, "end": 3, "text": "q"}, "words_near": [], "events": []}, "frames": [], "face_crop": None}
        a._images_for = lambda kf: [b"x", b"y"]
        res = a._one_keyframe(kf, {"title": "T", "summary": "s", "chapters": []}, 0)
        self.assertEqual(res["scores"]["angry"], 70)
        self.assertEqual([c["repair"] for c in a.client.calls], [False, True])

    def test_one_keyframe_falls_back_to_text_only(self):
        a = analyze.Analyzer(synthetic_cfg(), client=self.FakeClient(["x", "y", '{"weights": {"calm": 100}}']))
        kf = {"idx": 0, "t": 2.0, "context": {"t": 2.0, "shot": 0, "segment": None, "words_near": [], "events": []}, "frames": [], "face_crop": None}
        a._images_for = lambda kf: [b"x"]
        res = a._one_keyframe(kf, {"title": "T", "summary": "s", "chapters": []}, 0)
        self.assertEqual(res["scores"]["calm"], 100)
        self.assertEqual([c["n_images"] for c in a.client.calls], [1, 0, 0])

    def test_llm_error_recorded_not_raised(self):
        from studio.llm.client import LLMError

        class Boom:
            usage_log = []

            def chat(self, *a, **k):
                raise LLMError("HTTP 500: boom")

        a = analyze.Analyzer(synthetic_cfg(), client=Boom())
        kf = {"idx": 3, "t": 2.0, "context": {"t": 2.0, "shot": 0, "segment": None, "words_near": [], "events": []}, "frames": []}
        self.assertIsNone(a._one_keyframe(kf, {"title": "T", "summary": "s", "chapters": []}, 3))
        self.assertIn("boom", a.errors[3])

    def test_run_keyframes_concurrent_and_ordered(self):
        class Counter(self.FakeClient):
            def chat(self, messages, images=None, max_tokens=1500, label=""):
                return {"text": '{"weights": {"calm": 100}}', "usage": {}, "model": "m", "seconds": 0}

        cfg = synthetic_cfg()
        cfg["llm"]["concurrency"] = 4
        a = analyze.Analyzer(cfg, client=Counter([]))
        kfs = [{"idx": i, "t": float(i), "context": {"t": float(i), "shot": 0, "segment": None, "words_near": [], "events": []}, "frames": []} for i in range(9)]
        results = a.run_keyframes(kfs, {"title": "T", "summary": "s", "chapters": []})
        self.assertEqual(len(results), 9)
        self.assertTrue(all(r is not None for r in results))

    def test_failed_keyframes_get_a_second_round(self):
        """Real-world case: half the keyframes come back HTTP 429 on the first pass."""
        from studio.llm.client import LLMError

        class Throttled(self.FakeClient):
            throttled = set()

            def chat(self, messages, images=None, max_tokens=1500, label=""):
                self.calls.append(label)
                if label in ("kf01", "kf03") and label not in self.throttled:
                    self.throttled.add(label)
                    raise LLMError("调用失败（接口限流 HTTP 429，已重试 6 次）：HTTP 429: {\"error\":{\"code\":\"1305\"}}")
                return {"text": '{"weights": {"calm": 100}}', "usage": {}, "model": "m", "seconds": 0}

        cfg = synthetic_cfg()
        cfg["llm"]["images"] = "on"
        a = analyze.Analyzer(cfg, client=Throttled([]))
        kfs = [{"idx": i, "t": float(i), "context": {"t": float(i), "shot": 0, "segment": None, "words_near": [], "events": []}, "frames": []} for i in range(5)]
        msgs = []
        results = a.run_keyframes(kfs, {"title": "T", "summary": "s", "chapters": []}, progress=lambda s, p, m: msgs.append(m))
        self.assertEqual(len(results), 5)
        self.assertTrue(all(r is not None for r in results))
        self.assertFalse(a.errors)
        self.assertEqual(a.error_summary(), "")
        self.assertEqual(sorted(x for x in a.client.calls if x in ("kf01", "kf03")), ["kf01", "kf01", "kf03", "kf03"])
        self.assertTrue(any("补跑" in m for m in msgs))

    def test_errors_summarised_when_still_failing(self):
        from studio.llm.client import LLMError

        class Boom(self.FakeClient):
            def chat(self, messages, images=None, max_tokens=1500, label=""):
                raise LLMError("调用失败（接口限流 HTTP 429，已重试 6 次）：HTTP 429: x")

        a = analyze.Analyzer(synthetic_cfg(), client=Boom([]))
        kfs = [{"idx": i, "t": float(i), "context": {"t": float(i), "shot": 0, "segment": None, "words_near": [], "events": []}, "frames": []} for i in range(3)]
        results = a.run_keyframes(kfs, {"title": "T", "summary": "s", "chapters": []})
        self.assertEqual(results, [None, None, None])
        self.assertEqual(a.error_summary(), "接口限流 HTTP 429 ×3")

    def test_run_global_repairs_and_falls_back_to_transcript_chapters(self):
        info = analyze.Analyzer(synthetic_cfg(), client=self.FakeClient(["garbage", '{"title": "标题", "chapters": [{"t": 3, "label": "b"}, {"t": 1, "label": "a"}]}'])).run_global(
            {"duration": 10, "outro_start": 8, "cuts": [], "shots": [{"start": 0, "end": 10}], "video": "v.mp4", "freeze_runs": []},
            {"segments": [{"start": 0.5, "end": 2, "text": "你好", "words": []}], "text": "你好", "energy": []})
        self.assertEqual(info["title"], "标题")
        self.assertEqual([c["label"] for c in info["chapters"]], ["a", "b"])
        self.assertEqual(info["chapters"][0]["t"], 0.0)

    def test_content_filter_retries_with_sanitized_text(self):
        from studio.llm.client import ContentFilterError

        class FilterOnce:
            def __init__(self):
                self.calls = []
                self.usage_log = []

            def chat(self, messages, images=None, max_tokens=1500, label=""):
                self.calls.append((label, messages[1]["content"]))
                if label == "kf00":
                    raise ContentFilterError('HTTP 400: {"contentFilter":[{"level":1}],"error":{"code":"1301"}}')
                return {"text": '{"quote": "再[*]一个", "face": "盯屏", "voice": "激昂", "buddy": "—", "weights": {"delight": 60, "focused": 40}, "drama": 65, "comment": "精彩"}',
                        "usage": {}, "model": "m", "seconds": 0.1}

        a = analyze.Analyzer(synthetic_cfg(), client=FilterOnce())
        kf = {"idx": 0, "t": 210.5, "context": {"t": 210.5, "shot": 0, "segment": {"start": 209, "end": 212, "text": "哇操你看这瞄准再杀一个"},
                                                 "prev_line": "连杀两个", "next_line": "", "words_near": [{"word": "杀", "start": 210.0}], "events": []},
              "frames": [], "face_crop": None}
        res = a._one_keyframe(kf, {"title": "T", "summary": "连杀", "chapters": []}, 0)
        self.assertIsNotNone(res)
        self.assertEqual(res["scores"]["delight"], 60)
        self.assertEqual(a.errors, {})
        self.assertEqual(a.client.calls[1][0], "kf00-safe")
        self.assertNotIn("哇操", a.client.calls[1][1])
        self.assertNotIn("连杀", a.client.calls[1][1])
        self.assertIn("中性词", a.client.calls[1][1])

    def test_global_content_filter_sanitizes_and_falls_back(self):
        from studio.llm.client import ContentFilterError

        class FilterGlobalOnce:
            def __init__(self):
                self.calls = []
                self.usage_log = []

            def chat(self, messages, images=None, max_tokens=1500, label=""):
                if label == "vision-probe":
                    return {"text": "橙色", "usage": {}, "model": "m", "seconds": 0.01}
                self.calls.append((label, messages[-1]["content"]))
                if label == "global":
                    raise ContentFilterError('HTTP 400: {"contentFilter":[{"level":1,"role":"assistant"}],"error":{"code":"1301"}}')
                return {"text": '{"title": "电竞解说反应", "chapters": [{"t": 0, "label": "开局"}]}',
                        "usage": {}, "model": "m", "seconds": 0.1}

        faces = {"duration": 20, "outro_start": 18, "cuts": [], "shots": [{"start": 0, "end": 20}], "video": "v.mp4", "freeze_runs": []}
        asr = {"segments": [{"start": 0.5, "end": 2.0, "text": "哇操连杀两个再杀一个", "words": []}], "text": "哇操连杀两个再杀一个", "energy": []}
        cfg = synthetic_cfg()
        cfg["llm"]["images"] = "on"
        a = analyze.Analyzer(cfg, client=FilterGlobalOnce())
        info = a.run_global(faces, asr)
        self.assertEqual(info["title"], "电竞解说反应")
        self.assertEqual(a.client.calls[1][0], "global-safe")
        self.assertNotIn("连杀", a.client.calls[1][1])
        self.assertIn("中性词", a.client.calls[1][1])

        class FilterGlobalAlways:
            usage_log = []

            def chat(self, *args, **kwargs):
                raise ContentFilterError('HTTP 400: {"code":"1301"}')

        a2 = analyze.Analyzer(cfg, client=FilterGlobalAlways())
        info2 = a2.run_global(faces, asr)
        self.assertEqual(info2["title"], "v")
        self.assertTrue(info2["chapters"])
        self.assertNotIn("连杀", info2["chapters"][0]["label"])

    def test_calibrate_keyframes_updates_only_valid_indices(self):
        class CalibClient:
            usage_log = []

            def chat(self, messages, images=None, max_tokens=1500, label=""):
                self.last = (label, len(images or []))
                return {"text": json.dumps({"updates": [
                    {"idx": 1, "weights": {"calm": 50, "focused": 30, "amused": 20}, "drama": 28, "comment": "浅笑观看回放"},
                    {"idx": 99, "drama": 10},
                    {"idx": 2, "weights": {}, "drama": 75},
                ]}, ensure_ascii=False), "usage": {}, "model": "m", "seconds": 0.1}

        cc = CalibClient()
        cfg = synthetic_cfg()
        cfg["llm"]["calibrate"] = True
        a = analyze.Analyzer(cfg, client=cc)
        kfs = [{"idx": i, "t": float(i * 2), "context": {"shot": 0, "audio_z": 0.2, "motion_z": 0.1}} for i in range(4)]
        results = [{"scores": {"calm": 100}, "drama": 30, "quote": f"q{i}", "face": "f", "voice": "v", "buddy": "—", "comment": "old"} for i in range(4)]
        changed = a.calibrate_keyframes(kfs, results, {"title": "T", "summary": "S"})
        self.assertEqual(changed, 2)
        self.assertEqual(cc.last, ("calibrate", 0))
        self.assertEqual(results[1]["scores"]["calm"], 50)
        self.assertEqual(results[1]["drama"], 28)
        self.assertEqual(results[1]["comment"], "浅笑观看回放")
        self.assertEqual(results[1]["quote"], "q1")
        self.assertEqual(results[2]["scores"]["calm"], 100)  # empty weights ignored
        self.assertEqual(results[2]["drama"], 75)

    def test_compose_motion_strip_asymmetric_portrait_and_landscape(self):
        import tempfile
        import cv2
        import numpy as np
        from studio import probe

        with tempfile.TemporaryDirectory() as tmp:
            for (h, w), exp_portrait in [((640, 360), True), ((360, 640), False)]:
                paths = []
                items = []
                for j in range(3):
                    p = Path(tmp) / f"f_{h}_{j}.jpg"
                    probe.write_image(p, np.full((h, w, 3), 40 * (j + 1), dtype=np.uint8))
                    paths.append(p)
                    items.append({"t": float(j) * 0.3})
                data = analyze._compose_motion_strip(paths, items)
                self.assertIsNotNone(data)
                img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if exp_portrait:
                    self.assertEqual(img.shape[1], 720)   # 480 curr + 240 side
                    self.assertGreaterEqual(img.shape[0], 850)
                else:
                    self.assertEqual(img.shape[1], 640)   # 640 curr on top
                    self.assertEqual(img.shape[0], 540)   # 360 curr + 180 prev/next

    def test_omni_body_and_window_grouping(self):
        cfg = synthetic_cfg()
        cfg["llm"]["model"] = "qwen3.8-omni-flash"
        cfg["llm"]["audio_mode"] = "auto"
        c = Client(cfg)
        body = c._body([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                       images=[b"\xff\xd8jpg"], max_tokens=200, audio=b"ID3mp3", stream=True)
        self.assertTrue(body["stream"])
        self.assertEqual(body["enable_thinking"], False)
        self.assertEqual(body["messages"][1]["content"][0]["type"], "input_audio")
        self.assertEqual(body["messages"][1]["content"][1]["type"], "image_url")
        self.assertEqual(body["messages"][1]["content"][2]["type"], "text")

        a = analyze.Analyzer(cfg)
        self.assertTrue(a.is_omni())
        self.assertEqual(a.vision_label, "omni_audio_video")
        kfs = [{"idx": i, "t": float(i * 4)} for i in range(10)]
        wins = a._group_omni_windows(kfs, max_span=20.0, max_count=6)
        self.assertEqual(len(wins), 2)
        self.assertEqual([len(w) for w in wins], [6, 4])

    def test_realtime_ws_url_and_fatal_404(self):
        from studio.llm.client import is_realtime_model, realtime_ws_url

        self.assertTrue(is_realtime_model("qwen3.8-omni-flash-Realtime"))
        self.assertFalse(is_realtime_model("qwen3.8-omni-flash"))
        self.assertEqual(
            realtime_ws_url("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen3.8-omni-flash-Realtime"),
            "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime",
        )
        self.assertEqual(
            realtime_ws_url("https://ws123.cn-beijing.maas.aliyuncs.com/compatible-mode/v1", "qwen3.8-omni-flash-realtime"),
            "wss://ws123.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime",
        )

        cfg = synthetic_cfg()
        cfg["llm"]["model"] = "qwen3.8-omni-flash-realtime"
        cfg["llm"]["audio_mode"] = "auto"

        class Fail404:
            usage_log = []

            def chat(self, *args, **kwargs):
                raise LLMError('HTTP 404: {"error":{"message":"Model not exist.","code":"model_not_found"}}')

        with tempfile.TemporaryDirectory() as d:
            import cv2, numpy as np
            jd = Path(d)
            ok, buf = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
            self.assertTrue(ok)
            (jd / "f0.jpg").write_bytes(buf.tobytes())
            a = analyze.Analyzer(cfg, client=Fail404(), job_dir=jd)
            kfs = [{"idx": 0, "t": 1.0, "frames": [{"path": "f0.jpg"}], "context": {}}]
            with self.assertRaises(LLMError) as ctx:
                a._one_omni_window(str(jd / "missing.mp4"), 10.0, 0, [(0, kfs[0])])
            self.assertIn("404", str(ctx.exception))

    def test_stage_b_zero_hits_raises_llm_error(self):
        from unittest import mock as um
        from studio import pipeline

        cfg = synthetic_cfg()
        cfg["llm"]["model"] = "bad-tts-model"
        faces, asr = synthetic_job()
        track = {"duration": 10.0, "outro_start": 10.0, "samples": [[0.0, [0.1, 0.1, 0.2, 0.2], 0.0]]}
        kfs = [{"idx": 0, "t": 1.0, "why": "start", "frames": [], "context": {}}]

        class FakeZeroAnalyzer:
            def __init__(self, *args, **kwargs):
                self.errors = {0: 'HTTP 404: Model not exist.'}
                self.vision_label = "omni_audio_video"
                self.client = type("C", (), {"usage_log": []})()

            def is_omni(self):
                return True

            def run_omni_keyframes(self, *args, **kwargs):
                return [None]

            def run_omni_global(self, *args, **kwargs):
                return {"title": "t", "chapters": [], "stage_labels": {}}

            def error_summary(self):
                return "1 个失败：Model not exist."

        with tempfile.TemporaryDirectory() as d:
            job = type("J", (), {"dir": Path(d), "video": Path(d) / "v.mp4",
                                 "save": lambda self, name, data: (self.dir / name).write_text(json.dumps(data), encoding="utf-8")})()
            with um.patch.object(pipeline, "Analyzer", FakeZeroAnalyzer):
                with self.assertRaises(LLMError) as ctx:
                    pipeline.stage_b(job, faces, track, asr, kfs, cfg, mock=False)
            self.assertIn("0/1", str(ctx.exception))
            self.assertIn("语音合成/转写", str(ctx.exception))
            self.assertFalse((Path(d) / "emotion_data.json").exists())

    def test_realtime_transcription_captured_and_passed_to_global(self):
        from unittest import mock as um
        from studio.llm import prompts

        events = [
            {"type": "session.created", "session": {"id": "s1"}},
            {"type": "session.updated", "session": {"id": "s1"}},
            {"type": "conversation.item.input_audio_transcription.completed", "transcript": "你说实话", "language": "zh", "emotion": "happy"},
            {"type": "response.text.delta", "delta": '{"scene":"ok","items":[]}'},
            {"type": "response.done", "response": {"status": "completed", "usage": {"input_tokens": 120, "output_tokens": 15}}},
        ]

        class FakeWS:
            def __init__(self):
                self._i = 0
                self.sent = []

            def settimeout(self, _t):
                pass

            def send(self, s):
                self.sent.append(json.loads(s))

            def recv(self):
                ev = events[self._i]
                self._i += 1
                return json.dumps(ev)

            def close(self):
                pass

        fake_mod = type("WSMod", (), {"create_connection": staticmethod(lambda *a, **k: FakeWS()), "WebSocketTimeoutException": TimeoutError})
        cfg = synthetic_cfg()
        cfg["llm"]["base_url"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        cfg["llm"]["model"] = "qwen3.8-omni-flash-realtime"
        cfg["llm"]["api_key"] = "test-key"
        c = Client(cfg)
        with um.patch.dict(sys.modules, {"websocket": fake_mod}):
            resp = c.chat([{"role": "user", "content": "hi"}], pcm=b"\x00\x00" * 8000, label="omni00")
        self.assertEqual(resp["text"], '{"scene":"ok","items":[]}')
        self.assertEqual(resp["realtime_asr"], {"transcript": "你说实话", "language": "zh", "emotion": "happy"})
        self.assertEqual(c.usage_log[-1]["rt_emotion"], "happy")
        self.assertEqual(c.usage_log[-1]["prompt_tokens"], 120)

        faces, _ = synthetic_job()
        gu = prompts.omni_global_user(
            faces, [], [], ["连麦调侃"],
            rt_asr=[{"t0": 0.0, "t1": 8.4, **resp["realtime_asr"]}],
        )
        self.assertIn("你说实话", gu)
        self.assertIn("声学情绪：happy", gu)

    def test_omni_green_box_and_missed_frame_retry(self):
        import cv2
        import numpy as np
        from unittest import mock as um

        cfg = synthetic_cfg()
        cfg["llm"]["model"] = "qwen3.8-omni-flash-realtime"
        cfg["llm"]["api_key"] = "test-key"
        with tempfile.TemporaryDirectory() as d:
            jd = Path(d)
            ok, buf = cv2.imencode(".jpg", np.zeros((200, 200, 3), dtype=np.uint8))
            self.assertTrue(ok)
            (jd / "f0.jpg").write_bytes(buf.tobytes())
            kf_plain = {"idx": 0, "t": 1.0, "frames": [{"path": "f0.jpg"}], "context": {}}
            kf_boxed = {"idx": 0, "t": 1.0, "frames": [{"path": "f0.jpg"}], "context": {}, "_box": [0.2, 0.2, 0.5, 0.5]}
            a = analyze.Analyzer(cfg, client=type("C", (), {"usage_log": []})(), job_dir=jd)
            img_plain = cv2.imdecode(np.frombuffer(a._omni_frame_jpeg(kf_plain, width=200), dtype=np.uint8), cv2.IMREAD_COLOR)
            img_boxed = cv2.imdecode(np.frombuffer(a._omni_frame_jpeg(kf_boxed, width=200), dtype=np.uint8), cv2.IMREAD_COLOR)
            # Green border pixel at (x=40, y=40) -> high G channel vs plain black frame
            self.assertGreater(int(img_boxed[40, 40, 1]) - int(img_plain[40, 40, 1]), 150)

            # Retry missed frame (first call drops kf[1], retry recovers kf[1])
            calls = []
            def fake_win(_vp, _dur, w_idx, batch, _prog=None):
                calls.append([idx for idx, _ in batch])
                if len(calls) == 1:
                    a.errors[1] = "Omni 窗口缺少该关键帧输出"
                    return {0: {"scores": {"calm": 100}, "drama": 10, "comment": "ok"}}, "s1", None
                return {1: {"scores": {"amused": 100}, "drama": 60, "comment": "recovered"}}, "s2", {"t0": 0, "t1": 5, "transcript": "ha", "emotion": "happy"}

            kfs = [
                {"idx": 0, "t": 1.0, "frames": [{"path": "f0.jpg"}], "context": {}},
                {"idx": 1, "t": 3.0, "frames": [{"path": "f0.jpg"}], "context": {}},
            ]
            with um.patch.object(a, "_one_omni_window", side_effect=fake_win):
                res = a.run_omni_keyframes("v.mp4", kfs, {"duration": 10.0})
            self.assertEqual(calls, [[0, 1], [1]])
            self.assertEqual(res[0]["comment"], "ok")
            self.assertEqual(res[1]["comment"], "recovered")
            self.assertEqual(a.errors, {})
            self.assertEqual(len(a.omni_asr), 1)


if __name__ == "__main__":
    unittest.main()
