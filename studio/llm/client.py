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
import threading
import time
import urllib.error
import urllib.request

from studio import config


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
    def chat(self, messages, images=None, max_tokens=1500, label="", audio=None, stream=False):
        """messages: [{"role": "system"|"user", "content": str}, ...]; images: list of JPEG bytes; audio: optional MP3 bytes.

        Returns {"text", "usage", "model", "seconds"}.
        """
        if not self.base_url or not self.model:
            raise LLMError("未配置 API 地址或模型名（设置页 → 大模型 API）")
        if not self.api_key:
            raise LLMError("未配置 API Key（设置页 → 大模型 API）")
        use_stream = bool(stream or ("omni" in self.model.lower() and self.protocol != "anthropic"))
        body = self._body(messages, images or [], max_tokens, audio=audio, stream=use_stream)
        last = None
        plain = rate = 0            # failed attempts so far: other reasons / HTTP 429
        while True:
            self._check_stop()
            text, usage, model = None, None, None
            t0 = time.time()
            try:
                text, usage, model = self._send(body, stream=use_stream)
                record = {"label": label, "model": model or self.model, "seconds": round(time.time() - t0, 2), **(usage or {})}
                self.usage_log.append(record)
                pt = record.get("prompt_tokens")
                ct = record.get("completion_tokens")
                tok_txt = f"，{pt}+{ct} tok" if pt is not None and ct is not None else ""
                if label and label not in ("test",):
                    self._emit_event(f"[{label}] 完成：{record['seconds']:.1f}s{tok_txt}")
                return {"text": text, "usage": usage, "model": model, "seconds": record["seconds"]}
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
