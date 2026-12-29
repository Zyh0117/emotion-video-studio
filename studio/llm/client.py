"""Minimal chat client on the stdlib only.

Two wire protocols share one interface:
  * openai    -> POST {base_url}/chat/completions  (OpenAI, BigModel, DashScope compatible-mode, ...)
  * anthropic -> POST {base_url}/v1/messages      (Anthropic-style endpoints, e.g. BigModel /api/anthropic)
Images are passed as raw JPEG bytes and encoded per protocol. Retries cover rate
limits and server errors; other 4xx fail fast with the provider's message.

HTTP 429 gets its own, larger retry budget: every worker thread shares one cool-down
(one thread being throttled holds the others back) and after two throttles the client
sends one request at a time for the rest of the job.
"""
from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlencode, urlparse

from studio import config


def is_realtime_model(model):
    """True for WebSocket Realtime Omni models (e.g. qwen3.8-omni-flash-realtime)."""
    return "realtime" in (model or "").lower()


def realtime_ws_url(base_url, model):
    """Derive a DashScope / compatible Realtime WebSocket URL from base_url and model."""
    b = (base_url or "").strip().rstrip("/")
    # DashScope expects lowercase model IDs like qwen3.8-omni-flash-realtime.
    m = re.sub(r"realtime", "realtime", (model or "").strip(), flags=re.I)
    if b.startswith(("ws://", "wss://")):
        return b if "model=" in b else f"{b}?{urlencode({'model': m})}"
    p = urlparse(b)
    host = p.netloc or ""
    if "dashscope" in host.lower() or "maas.aliyuncs.com" in host.lower():
        scheme = "ws" if p.scheme == "http" else "wss"
        return f"{scheme}://{host}/api-ws/v1/realtime?{urlencode({'model': m})}"
    scheme = "ws" if p.scheme == "http" else "wss"
    return f"{scheme}://{host}/v1/realtime?{urlencode({'model': m})}"


def _cap_jpeg_bytes(img_bytes, max_raw=180_000):
    """Keep JPEG raw bytes under DashScope Realtime's 256 KB base64 limit."""
    if not img_bytes or len(img_bytes) <= max_raw:
        return img_bytes
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return img_bytes
        for scale in (1.0, 0.8, 0.65, 0.5, 0.35):
            if scale < 1.0:
                h = max(32, int(round(img.shape[0] * scale)))
                w = max(32, int(round(img.shape[1] * scale)))
                cur = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            else:
                cur = img
            for q in (78, 65, 52):
                ok, buf = cv2.imencode(".jpg", cur, [cv2.IMWRITE_JPEG_QUALITY, q])
                if ok and len(buf) <= max_raw:
                    return buf.tobytes()
    except Exception:  # noqa: BLE001
        pass
    return img_bytes


class LLMError(RuntimeError):
    pass


class CancelledError(LLMError):
    pass


class ContentFilterError(LLMError):
    """Raised when the provider rejects input/output under a safety/content filter (e.g. Zhipu 1301)."""
    pass


def _is_content_filter(text):
    t = (text or "").lower()
    return "contentfilter" in t or '"code":"1301"' in t.replace(" ", "") or "sensitive" in t


def _redact(text, secret):
    return text.replace(secret, "***") if secret else text


class Client:
    def __init__(self, cfg=None):
        self.cfg = cfg or config.load()
        llm = self.cfg["llm"]
        self.protocol = (llm.get("protocol") or "openai").lower()
        self.base_url = (llm.get("base_url") or "").rstrip("/")
        self.model = llm.get("model") or ""
        self.api_key = llm.get("api_key") or ""
        self.temperature = llm.get("temperature", 0.3)
        self.timeout = float(llm.get("timeout", 180))
        self.max_retries = int(llm.get("max_retries", 3))
        self.rate_retries = int(llm.get("rate_limit_retries", 6))   # extra attempts when the endpoint answers 429
        # Shared across worker threads (see module docstring).
        self.cooldown_until = 0.0
        self.rate_hits = 0
        self.serialize = False
        self._gate = threading.Lock()
        self._serial = threading.Lock()
        self._sleep = time.sleep
        self.should_stop = None
        self.on_event = None
        self.usage_log = []

    def _check_stop(self):
        if self.should_stop and self.should_stop():
            raise CancelledError("已手动停止")

    def _emit_event(self, msg):
        if self.on_event and msg:
            try:
                self.on_event(msg)
            except Exception:  # noqa: BLE001
                pass

    def _sleep_cancelable(self, delay, label="", reason=""):
        end = time.time() + max(0.0, delay)
        last_sec = None
        while True:
            self._check_stop()
            rem = end - time.time()
            if rem <= 0:
                return
            sec = int(rem + 0.99)
            if reason and sec != last_sec:
                last_sec = sec
                self._emit_event(f"{reason}，{sec}s 后重试…")
            self._sleep(min(0.25, rem))

    # ------------------------------------------------------------------ public
    def chat(self, messages, images=None, max_tokens=1500, label="", audio=None, stream=False,
             pcm=None, image_times=None, window_t0=0.0):
        """messages: [{"role": "system"|"user", "content": str}, ...]; images: list of JPEG bytes; audio: optional MP3 bytes; pcm: optional 16kHz s16 mono PCM bytes (for Realtime WS).

        Returns {"text", "usage", "model", "seconds"}.
        """
        if not self.base_url or not self.model:
            raise LLMError("未配置 API 地址或模型名（设置页 → 大模型 API）")
        if not self.api_key:
            raise LLMError("未配置 API Key（设置页 → 大模型 API）")
        realtime = is_realtime_model(self.model) and self.protocol != "anthropic"
        use_stream = False if realtime else bool(stream or ("omni" in self.model.lower() and self.protocol != "anthropic"))
        body = None if realtime else self._body(messages, images or [], max_tokens, audio=audio, stream=use_stream)
        last = None
        plain = rate = 0            # failed attempts so far: other reasons / HTTP 429
        while True:
            self._check_stop()
            text, usage, model, rt_asr = None, None, None, None
            t0 = time.time()
            try:
                if realtime:
                    text, usage, model, rt_asr = self._send_realtime(messages, images or [], pcm=pcm, image_times=image_times, window_t0=window_t0)
                else:
                    text, usage, model = self._send(body, stream=use_stream)
                record = {"label": label, "model": model or self.model, "seconds": round(time.time() - t0, 2), **(usage or {})}
                if rt_asr and rt_asr.get("emotion"):
                    record["rt_emotion"] = rt_asr["emotion"]
                self.usage_log.append(record)
                pt = record.get("prompt_tokens")
                ct = record.get("completion_tokens")
                tok_txt = f"，{pt}+{ct} tok" if pt is not None and ct is not None else ""
                emo_txt = f" · 声学情绪：{rt_asr['emotion']}" if (rt_asr and rt_asr.get("emotion")) else ""
                if label and label not in ("test",):
                    self._emit_event(f"[{label}] 完成：{record['seconds']:.1f}s{tok_txt}{emo_txt}")
                out = {"text": text, "usage": usage, "model": model, "seconds": record["seconds"]}
                if rt_asr:
                    out["realtime_asr"] = rt_asr
                return out
            except CancelledError:
                raise
            except _Retryable as exc:
                self._check_stop()
                last = exc
                if exc.rate_limited:
                    rate += 1
                    if rate > self.rate_retries:
                        break
                    delay = exc.retry_after or min(60.0, 3.0 * 2 ** (rate - 1))
                    self._note_rate_limit(delay)
                    self._sleep_cancelable(delay, label, f"[{label}] HTTP 429 限流（第 {rate}/{self.rate_retries} 次）")
                else:
                    plain += 1
                    if plain > self.max_retries:
                        break
                    delay = exc.retry_after or min(12.0, 1.5 * 2 ** (plain - 1))
                    self._sleep_cancelable(delay, label, f"[{label}] 暂态异常重试（第 {plain}/{self.max_retries} 次）")
        if last.rate_limited:
            raise LLMError(f"调用失败（接口限流 HTTP 429，已重试 {rate - 1} 次）：{last}")
        raise LLMError(f"调用失败（已重试 {plain - 1} 次）：{last}")

    def test(self):
        """Tiny text-only call for the settings page."""
        t0 = time.time()
        res = self.chat([{"role": "user", "content": "只回复两个字：收到"}], max_tokens=16, label="test")
        return {"ok": True, "seconds": round(time.time() - t0, 2), "model": res["model"], "reply": res["text"][:40]}

    # ------------------------------------------------------- throttling helpers
    def _wait_turn(self):
        """Block until the shared cool-down is over (it may be extended while we wait)."""
        while True:
            self._check_stop()
            with self._gate:
                wait = self.cooldown_until - time.time()
            if wait <= 0:
                return
            self._sleep(min(wait, 0.25))

    def _note_rate_limit(self, delay):
        with self._gate:
            self.rate_hits += 1
            self.cooldown_until = max(self.cooldown_until, time.time() + delay)
            if self.rate_hits >= 2:
                self.serialize = True

    def _send(self, body, stream=False):
        if not self.serialize:
            return self._post_stream(body) if stream else self._post(body)
        with self._serial:
            self._wait_turn()
            return self._post_stream(body) if stream else self._post(body)

    def _send_realtime(self, messages, images, pcm=None, image_times=None, window_t0=0.0):
        if not self.serialize:
            return self._post_realtime(messages, images, pcm=pcm, image_times=image_times, window_t0=window_t0)
        with self._serial:
            self._wait_turn()
            return self._post_realtime(messages, images, pcm=pcm, image_times=image_times, window_t0=window_t0)

    def _post_realtime(self, messages, images, pcm=None, image_times=None, window_t0=0.0):
        """Run one manual-turn multimodal request over DashScope's Realtime WebSocket API."""
        try:
            import websocket
        except ImportError as exc:
            raise LLMError("缺少 websocket-client 依赖，请执行 pip install websocket-client>=1.6") from exc

        url = realtime_ws_url(self.base_url, self.model)
        sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
        user_parts = []
        for m in messages:
            if m.get("role") == "user" and m.get("content"):
                user_parts.append(str(m["content"]))
            elif m.get("role") == "assistant" and m.get("content"):
                user_parts.append(f"[上一轮输出]\n{m['content']}")
        instructions = "\n\n".join(sys_parts) or "你是一个精准的视频情绪分析助手。"
        user_text = "\n\n".join(user_parts) or "请分析当前输入。"
        imgs = [_cap_jpeg_bytes(b) for b in (images or []) if b]
        pcm_bytes = bytes(pcm) if pcm else b""

        ws = None
        try:
            try:
                ws = websocket.create_connection(
                    url,
                    header=[f"Authorization: Bearer {self.api_key}"],
                    timeout=min(30.0, self.timeout),
                )
            except Exception as exc:
                msg = _redact(str(exc), self.api_key)
                if "429" in msg:
                    raise _Retryable(f"HTTP 429: {msg[:200]}", rate_limited=True)
                if any(code in msg for code in ("401", "403", "404")):
                    raise LLMError(f"Realtime WebSocket 握手失败：{msg[:260]}")
                raise _Retryable(f"Realtime 连接失败: {msg[:200]}")

            def recv_ev(deadline):
                while True:
                    self._check_stop()
                    rem = deadline - time.time()
                    if rem <= 0:
                        raise _Retryable("Realtime 响应超时")
                    ws.settimeout(min(0.6, rem))
                    try:
                        raw = ws.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    except Exception as exc:
                        raise _Retryable(f"Realtime 接收中断: {_redact(str(exc), self.api_key)[:160]}")
                    if not raw:
                        raise _Retryable("Realtime 连接被关闭")
                    try:
                        return json.loads(raw)
                    except ValueError:
                        continue

            deadline = time.time() + self.timeout
            # Wait for session.created
            while True:
                ev = recv_ev(deadline)
                et = ev.get("type")
                if et == "error":
                    em = _redact(json.dumps(ev.get("error") or ev, ensure_ascii=False)[:300], self.api_key)
                    if _is_content_filter(em):
                        raise ContentFilterError(em)
                    raise LLMError(f"Realtime 错误：{em}")
                if et == "session.created":
                    break

            # Configure manual turn detection + text-only output (no wasted TTS audio)
            ws.send(json.dumps({
                "type": "session.update",
                "session": {
                    "modalities": ["text"],
                    "instructions": instructions,
                    "input_audio_format": "pcm",
                    "turn_detection": None,
                },
            }))
            while True:
                ev = recv_ev(deadline)
                et = ev.get("type")
                if et == "error":
                    em = _redact(json.dumps(ev.get("error") or ev, ensure_ascii=False)[:300], self.api_key)
                    raise LLMError(f"Realtime session.update 失败：{em}")
                if et == "session.updated":
                    break

            # DashScope requires at least one audio chunk before input_image_buffer.append.
            need_commit = False
            if pcm_bytes:
                need_commit = True
                chunk = 16000  # 0.5 s @ 16 kHz s16 mono
                total_chunks = max(1, (len(pcm_bytes) + chunk - 1) // chunk)
                idx = 0
                for ci in range(total_chunks):
                    self._check_stop()
                    part = pcm_bytes[ci * chunk : (ci + 1) * chunk]
                    if part:
                        ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(part).decode("ascii")}))
                    cur_t = float(window_t0) + (ci + 1) * 0.5
                    while idx < len(imgs):
                        should_send = (
                            float(image_times[idx]) <= cur_t + 0.5
                            if image_times and idx < len(image_times)
                            else ci == total_chunks - 1
                        )
                        if not should_send:
                            break
                        ws.send(json.dumps({"type": "input_image_buffer.append", "image": base64.b64encode(imgs[idx]).decode("ascii")}))
                        idx += 1
                while idx < len(imgs):
                    ws.send(json.dumps({"type": "input_image_buffer.append", "image": base64.b64encode(imgs[idx]).decode("ascii")}))
                    idx += 1
            elif imgs:
                need_commit = True
                ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\x00\x00" * 8000).decode("ascii")}))
                for b in imgs:
                    ws.send(json.dumps({"type": "input_image_buffer.append", "image": base64.b64encode(b).decode("ascii")}))

            if need_commit:
                ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            ws.send(json.dumps({
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_text}],
                },
            }))
            ws.send(json.dumps({"type": "response.create"}))

            deltas, final_text, usage = [], "", {}
            rt_texts, rt_lang, rt_emo = [], "", ""
            while True:
                ev = recv_ev(deadline)
                et = ev.get("type")
                if et == "conversation.item.input_audio_transcription.completed":
                    tr = str(ev.get("transcript") or "").strip()
                    if tr:
                        rt_texts.append(tr)
                    if ev.get("language"):
                        rt_lang = str(ev["language"]).strip()
                    if ev.get("emotion"):
                        rt_emo = str(ev["emotion"]).strip()
                elif et in ("response.text.delta", "response.output_text.delta"):
                    if ev.get("delta"):
                        deltas.append(ev["delta"])
                elif et in ("response.text.done", "response.output_text.done"):
                    if ev.get("text"):
                        final_text = ev["text"]
                elif et == "response.done":
                    resp_obj = ev.get("response") or {}
                    st = resp_obj.get("status")
                    u = resp_obj.get("usage") or {}
                    if u:
                        usage = {
                            "prompt_tokens": u.get("input_tokens"),
                            "completion_tokens": u.get("output_tokens"),
                        }
                    if st == "failed":
                        det = _redact(json.dumps(resp_obj.get("status_details") or resp_obj, ensure_ascii=False)[:300], self.api_key)
                        if _is_content_filter(det):
                            raise ContentFilterError(det)
                        raise LLMError(f"Realtime 响应失败：{det}")
                    break
                elif et == "error":
                    em = _redact(json.dumps(ev.get("error") or ev, ensure_ascii=False)[:300], self.api_key)
                    if _is_content_filter(em):
                        raise ContentFilterError(em)
                    if "429" in em or "rate" in em.lower() or "throttl" in em.lower():
                        raise _Retryable(f"HTTP 429: {em[:200]}", rate_limited=True)
                    raise LLMError(f"Realtime 错误：{em}")
            text = final_text or "".join(deltas)
            if not text:
                raise _Retryable("Realtime 响应为空")
            rt_asr = None
            if rt_texts or rt_emo:
                rt_asr = {"transcript": " ".join(rt_texts), "language": rt_lang, "emotion": rt_emo}
            return text, usage, self.model, rt_asr
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:  # noqa: BLE001
                    pass

    # ----------------------------------------------------------------- private
    def _headers(self, content_type="application/json"):
        if self.protocol == "anthropic":
            return {"Content-Type": content_type, "x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        return {"Content-Type": content_type, "Authorization": f"Bearer {self.api_key}"}

    def _body(self, messages, images, max_tokens, audio=None, stream=False):
        b64 = [base64.b64encode(img).decode("ascii") for img in images]
        b64_audio = base64.b64encode(audio).decode("ascii") if audio else None
        attached = False
        if self.protocol == "anthropic":
            system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
            out_msgs = []
            for m in messages:
                if m["role"] == "system":
                    continue
                if m["role"] == "user" and b64 and not attached:
                    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": d}} for d in b64]
                    content.append({"type": "text", "text": m["content"]})
                    out_msgs.append({"role": "user", "content": content})
                    attached = True
                else:
                    out_msgs.append({"role": m["role"], "content": m["content"]})
            body = {"model": self.model, "max_tokens": max_tokens, "temperature": self.temperature, "messages": out_msgs}
            if system:
                body["system"] = system
            return body
        out_msgs = []
        for m in messages:
            if m["role"] == "user" and (b64 or b64_audio) and not attached:
                content = []
                if b64_audio:
                    content.append({"type": "input_audio", "input_audio": {"data": f"data:;base64,{b64_audio}", "format": "mp3"}})
                    content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{d}"}} for d in b64]
                    content.append({"type": "text", "text": m["content"]})
                else:
                    content.append({"type": "text", "text": m["content"]})
                    content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{d}"}} for d in b64]
                out_msgs.append({"role": "user", "content": content})
                attached = True
            else:
                out_msgs.append({"role": m["role"], "content": m["content"]})
        body = {"model": self.model, "max_tokens": max_tokens, "temperature": self.temperature, "messages": out_msgs}
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        ml = self.model.lower()
        if ml.startswith("glm"):
            body["thinking"] = {"type": "disabled"}  # skip GLM's chain-of-thought: we want plain JSON, fast
        elif "omni" in ml and "qwen" in ml:
            body["enable_thinking"] = False          # keep Qwen Omni fast & deterministic for structured JSON
        return body

    def _post_stream(self, body):
        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=self._headers(), method="POST")
        chunks, usage, model = [], {}, None
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    self._check_stop()
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    if obj.get("model"):
                        model = obj["model"]
                    if obj.get("usage"):
                        u = obj["usage"]
                        usage = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens")}
                    for ch in obj.get("choices") or []:
                        delta = (ch.get("delta") or {}).get("content")
                        if delta:
                            chunks.append(delta)
        except urllib.error.HTTPError as exc:
            text = _redact(exc.read().decode("utf-8", "replace"), self.api_key)
            if exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                raise _Retryable(f"HTTP 429: {text[:200]}", rate_limited=True,
                                 retry_after=float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
            if exc.code >= 500:
                raise _Retryable(f"HTTP {exc.code}: {text[:200]}")
            if exc.code == 400 and _is_content_filter(text):
                raise ContentFilterError(f"HTTP {exc.code}: {text[:300]}")
            raise LLMError(f"HTTP {exc.code}: {text[:300]}")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise _Retryable(f"{type(exc).__name__}: {exc}")
        text = "".join(chunks)
        if not text:
            raise _Retryable("流式响应为空")
        return text, usage, model

    def _post(self, body):
        url = f"{self.base_url}/v1/messages" if self.protocol == "anthropic" else f"{self.base_url}/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=self._headers(), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            text = _redact(exc.read().decode("utf-8", "replace"), self.api_key)
            if exc.code == 429:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                raise _Retryable(f"HTTP 429: {text[:200]}", rate_limited=True,
                                 retry_after=float(ra) if ra and ra.replace(".", "", 1).isdigit() else None)
            if exc.code >= 500:
                raise _Retryable(f"HTTP {exc.code}: {text[:200]}")
            if exc.code == 400 and _is_content_filter(text):
                raise ContentFilterError(f"HTTP {exc.code}: {text[:300]}")
            raise LLMError(f"HTTP {exc.code}: {text[:300]}")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise _Retryable(f"{type(exc).__name__}: {exc}")
        try:
            data = json.loads(raw)
        except ValueError:
            raise _Retryable(f"非 JSON 响应: {raw[:120]}")
        if "content" in data and isinstance(data["content"], list):     # anthropic
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
            return text, data.get("usage"), data.get("model")
        if "choices" in data:                                            # openai
            msg = data["choices"][0].get("message", {})
            text = msg.get("content") or msg.get("reasoning_content") or ""
            if isinstance(text, list):
                text = "".join(part.get("text", "") for part in text)
            usage = data.get("usage") or {}
            usage = {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}
            return text, usage, data.get("model")
        # Some gateways wrap errors in a 200.
        if "error" in data or "code" in data:
            msg = _redact(str(data.get("error") or data.get("msg") or data)[:300], self.api_key)
            if _is_content_filter(msg):
                raise ContentFilterError(msg)
            raise LLMError(msg)
        raise _Retryable("响应结构无法识别")


class _Retryable(Exception):
    def __init__(self, msg, rate_limited=False, retry_after=None):
        super().__init__(msg)
        self.rate_limited = rate_limited
        self.retry_after = retry_after
