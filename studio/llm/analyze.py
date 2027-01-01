"""Orchestrates the LLM passes: one global call, then one call per keyframe.

With a vision model the keyframe calls run concurrently with stills attached. When
`llm.images` is "off", or the "auto" probe finds the model cannot see, the calls run
one at a time in chronological order: local cues (expression, prosody, language) stand
in for pictures and each call is told the previous verdict for continuity.

`Analyzer._call` is the only place that talks to the model, so an offline
`MockAnalyzer` can replace the per-keyframe step and exercise the whole
pipeline without an API key.
"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from studio import dimensions, features
from studio.llm import prompts
from studio.llm.client import CancelledError, ContentFilterError, LLMError, Client, is_realtime_model
from studio.llm.parse import extract_json, parse_global, parse_keyframe, weights_from

OUTRO_WEIGHTS = {"calm": 60, "amused": 25, "focused": 15}
PROBE_QUESTION = "这张图片是什么颜色？只回答一个表示颜色的词，不要其他内容。"
_SENSITIVE_RE = re.compile(
    r"卧槽|哇操|我操|草泥马|他妈的|妈的|傻逼|二逼|尼玛|cnm|tmd|"
    r"五杀|四杀|三杀|双杀|连杀|击杀|单杀|首杀|反杀|补杀|再杀|杀了|杀死|杀一个|杀两个|"
    r"干死|弄死|打死|搞死|死亡|死去|死啦|爆头|枪毙|屁股|操|杀|死|牛逼|我靠|骚",
    re.I,
)
_SAFE_OUTPUT_HINT = "\n（安全提示：请用「淘汰/击败/拿下/精彩操作」等中性词概括，勿在输出中直接复述粗口或暴力字眼。）"


def _sanitize_text(text):
    return _SENSITIVE_RE.sub("[*]", text or "") if text else text


def _sanitize_asr(asr, strip_all=False):
    if strip_all:
        return {**asr, "segments": [], "text": ""}
    segs = [{**s, "text": _sanitize_text(s.get("text", ""))} for s in (asr.get("segments") or [])]
    return {**asr, "segments": segs, "text": _sanitize_text(asr.get("text", ""))}


def _sanitize_kf(kf, strip_all=False):
    c = dict(kf.get("context") or {})
    seg = c.get("segment")
    if strip_all:
        c["segment"] = {"start": seg.get("start", 0), "end": seg.get("end", 0), "text": "（台词已略，请结合画面判断）"} if seg else None
        c["prev_line"] = ""
        c["next_line"] = ""
        c["words_near"] = []
        c["lang"] = []
    else:
        if seg:
            c["segment"] = {**seg, "text": _sanitize_text(seg.get("text", ""))}
        c["prev_line"] = _sanitize_text(c.get("prev_line", ""))
        c["next_line"] = _sanitize_text(c.get("next_line", ""))
        c["words_near"] = [{**w, "word": _sanitize_text(w.get("word", ""))} for w in (c.get("words_near") or [])]
    return {**kf, "context": c}


def _is_fatal_config_error(msg):
    low = (msg or "").lower()
    return any(tok in low for tok in (
        "未配置", "model_not_found", "model not exist", "http 404",
        "http 401", "http 403", "invalid_api_key", "authentication",
    ))


def _model_hint(model):
    low = (model or "").lower()
    if "-tts" in low or "-asr" in low:
        return "（这是语音合成/转写专用模型，不支持对话标注，请改用 qwen3.8-omni-flash 或 qwen3.8-omni-flash-realtime）"
    return ""


def _sanitize_global(global_info, strip_all=False):
    if strip_all:
        return {**global_info, "summary": "（背景文字已略）"}
    return {
        **global_info,
        "title": _sanitize_text(global_info.get("title", "")),
        "summary": _sanitize_text(global_info.get("summary", "")),
    }


def prev_summary(res, t):
    """Compact verdict of one keyframe, fed to the next call in text mode."""
    if not res:
        return None
    top = sorted((res.get("scores") or {}).items(), key=lambda kv: -kv[1])[:2]
    names = " + ".join(f"{dimensions.DIM_MAP[k]['label']} {v}%" for k, v in top if v > 0 and k in dimensions.DIM_MAP)
    return {"t": round(float(t), 2), "top": names, "drama": res.get("drama"), "comment": res.get("comment", "")}


class Analyzer:
    def __init__(self, cfg, client=None, job_dir=None, should_stop=None):
        self.cfg = cfg
        self.client = client if client is not None else Client(cfg)
        self.should_stop = should_stop
        if hasattr(self.client, "should_stop") and should_stop is not None:
            self.client.should_stop = should_stop
        self.job_dir = Path(job_dir) if job_dir else None
        self.images_mode = str(cfg["llm"].get("images") or "auto").lower()
        self.vision = None            # None until resolved, then True / False
        self.vision_note = ""
        self._vision_lock = threading.Lock()
        self._system = {}
        self.errors = {}
        self.errors_b = {}
        self.omni_scenes = []
        self.omni_asr = []
        self._cur_frac = 0.0
        self.audio_mode = str(cfg["llm"].get("audio_mode") or "auto").lower()

    def is_omni(self):
        """True when native audio+image sliding-window mode should be used."""
        if self.audio_mode == "off":
            return False
        if self.audio_mode == "on":
            return True
        return "omni" in (self.cfg["llm"].get("model") or "").lower()

    def _check_stop(self):
        if self.should_stop and self.should_stop():
            raise CancelledError("已手动停止")

    def _bind_progress(self, progress):
        if hasattr(self.client, "on_event"):
            self.client.on_event = lambda msg: progress("llm", self._cur_frac, msg)

    @property
    def vision_label(self):
        if self.is_omni():
            return "omni_audio_video"
        return "unknown" if self.vision is None else ("images" if self.vision else "text")

    # ------------------------------------------------------------------ helpers
    def _call_full(self, messages, images, max_tokens, label, audio=None, stream=False,
                   pcm=None, image_times=None, window_t0=0.0):
        if pcm is not None:
            return self.client.chat(messages, images=images, pcm=pcm, image_times=image_times, window_t0=window_t0,
                                    stream=stream, max_tokens=max_tokens, label=label)
        if audio is not None or stream:
            return self.client.chat(messages, images=images, audio=audio, stream=stream, max_tokens=max_tokens, label=label)
        return self.client.chat(messages, images=images, max_tokens=max_tokens, label=label)

    def _call(self, messages, images, max_tokens, label, audio=None, stream=False,
              pcm=None, image_times=None, window_t0=0.0):
        return self._call_full(messages, images, max_tokens, label, audio=audio, stream=stream,
                               pcm=pcm, image_times=image_times, window_t0=window_t0)["text"]

    def _images_for(self, kf):
        if not self.job_dir:
            return []
        out = []
        raw_paths = [self.job_dir / item["path"] for item in (kf.get("frames") or []) if (self.job_dir / item["path"]).exists()]
        if len(raw_paths) >= 2:
            # Combine [t-0.3 | t | t+0.3] into one labelled horizontal strip so each call sends
            # 2 images (motion strip + face crop) instead of 4, cutting visual tokens & 429 pressure.
            strip = _compose_motion_strip(raw_paths, kf.get("frames") or [])
            if strip is not None:
                out.append(strip)
            else:
                out.extend(p.read_bytes() for p in raw_paths)
        elif raw_paths:
            out.append(raw_paths[0].read_bytes())
        if kf.get("face_crop") and (self.job_dir / kf["face_crop"]).exists():
            out.append((self.job_dir / kf["face_crop"]).read_bytes())
        return out

    def _overview_image(self):
        if not self.job_dir:
            return []
        fp = self.job_dir / "filmstrip.jpg"
        if fp.is_file():
            return [fp.read_bytes()]
        return []

    def _system_prompt(self, has_images):
        if has_images not in self._system:
            self._system[has_images] = prompts.keyframe_system(has_images)
        return self._system[has_images]

    # -------------------------------------------------------------- vision probe
    def supports_images(self):
        """True when keyframe stills should be attached. Resolves `llm.images = auto` once."""
        if self.images_mode == "off":
            self.vision = False
            return False
        if self.images_mode == "on":
            self.vision = True
            return True
        with self._vision_lock:
            if self.vision is None:
                self.vision, self.vision_note = self._probe_vision()
        return self.vision

    def _probe_vision(self):
        """One tiny call with a solid-colour picture: a model that sees it names the colour."""
        img = features.probe_image_bytes()
        if not img:
            return False, "无法生成探测图片"
        try:
            text = self._call([{"role": "user", "content": PROBE_QUESTION}], [img], 16, "vision-probe")
        except LLMError as exc:
            if "未配置" in str(exc):
                raise
            msg = str(exc)
            if msg.startswith("HTTP 4") and not msg.startswith("HTTP 429"):
                return False, msg[:80]          # the endpoint rejected the image: text-only model
            return True, "探测未完成，按支持图片处理"   # network hiccup: do not downgrade the whole job
        if features.probe_answer_sees_color(text):
            return True, ""
        return False, f"模型没看到图片（回答：{text.strip()[:30]}）"

    # -------------------------------------------------------------------- pass A
    def run_global(self, faces, asr, progress=None):
        progress = progress or (lambda *a: None)
        self._cur_frac = 0.02
        self._bind_progress(progress)
        self._check_stop()
        progress("llm", 0.02, "全局理解（附总览图）…")
        has_images = self.supports_images()
        self._check_stop()
        overview = self._overview_image() if has_images else []
        user_text = prompts.global_user(faces, asr, has_overview=bool(overview))
        messages = [
            {"role": "system", "content": prompts.GLOBAL_SYSTEM},
            {"role": "user", "content": user_text},
        ]
        obj = None
        try:
            text = self._call(messages, overview, 1200, "global")
            obj = extract_json(text)
            if obj is None:
                self._check_stop()
                progress("llm", 0.06, "全局理解 JSON 修复重试…")
                messages += [{"role": "assistant", "content": text[:4000]}, {"role": "user", "content": prompts.REPAIR}]
                # Repair is text-only: no need to re-upload images just to fix JSON syntax.
                obj = extract_json(self._call(messages, [], 1200, "global-repair"))
        except CancelledError:
            raise
        except ContentFilterError:
            # Zhipu 1301 often triggers when the model echoes gaming words ("连杀/再杀/哇操/屁股")
            # into the global summary. Retry with redacted transcript + neutral-word guidance,
            # then overview image only, and finally fall back cleanly so the job never crashes.
            for suffix, imgs, safe_asr in (
                ("global-safe", overview, _sanitize_asr(asr, strip_all=False)),
                ("global-safetext", [], _sanitize_asr(asr, strip_all=False)),
                ("global-notext", overview, _sanitize_asr(asr, strip_all=True)),
            ):
                self._check_stop()
                progress("llm", 0.04, "全局理解触发内容过滤，脱敏重试…")
                safe_user = prompts.global_user(faces, safe_asr, has_overview=bool(imgs)) + _SAFE_OUTPUT_HINT
                safe_msgs = [
                    {"role": "system", "content": prompts.GLOBAL_SYSTEM},
                    {"role": "user", "content": safe_user},
                ]
                try:
                    obj = extract_json(self._call(safe_msgs, imgs, 1200, suffix))
                    if obj is not None:
                        break
                except CancelledError:
                    raise
                except ContentFilterError:
                    continue
                except LLMError as exc:
                    if "未配置" in str(exc):
                        raise
                    break
            if obj is None:
                progress("llm", 0.07, "全局理解仍被内容过滤，改用本地章节回退继续分析…")
        info = parse_global(obj, faces)
        if not info["chapters"]:
            info["chapters"] = fallback_chapters(_sanitize_asr(asr, strip_all=False) if obj is None else asr, faces)
        if not info["title"]:
            info["title"] = Path(faces["video"]).stem
        progress("llm", 0.08, f"全局理解完成：《{info['title']}》")
        return info

    # -------------------------------------------------------------------- pass B
    def run_keyframes(self, kfs, global_info, progress=None):
        progress = progress or (lambda *a: None)
        self._bind_progress(progress)
        self._check_stop()
        has_images = self.supports_images()
        if self.images_mode == "auto" and self.vision_note:
            progress("llm", 0.08, self.vision_note if not has_images else "")
        results = self._pass(kfs, global_info, has_images, progress)
        failed = sorted(self.errors)
        if failed:
            self._check_stop()
            # Usually throttling: the client is already slowed down by now, so retry these one by one.
            progress("llm", 0.94, f"{len(failed)} 个关键帧调用失败（{self.error_summary()}），补跑…")
            for n, i in enumerate(failed):
                self._check_stop()
                self.errors.pop(i, None)
                prev = prev_summary(results[i - 1], kfs[i - 1]["t"]) if i > 0 else None
                results[i] = self._one_keyframe(kfs[i], global_info, i, has_images=has_images, prev=prev)
                self._cur_frac = 0.94 + 0.05 * ((n + 1) / max(1, len(failed)))
                progress("llm", self._cur_frac, f"补跑 {n + 1}/{len(failed)}")
        return results

    def error_summary(self):
        """Why keyframe calls failed, as one short phrase for the progress line."""
        vals = list(self.errors.values())
        if not vals:
            return ""
        limited = sum(1 for v in vals if "429" in v)
        if limited == len(vals):
            return f"接口限流 HTTP 429 ×{limited}"
        return f"{len(vals)} 个失败：" + "；".join(sorted({v.split("：")[-1][:40] for v in vals}))[:120]

    def _pass(self, kfs, global_info, has_images, progress):
        results = [None] * len(kfs)
        total = max(1, len(kfs))
        if not has_images:
            # Chronological, one at a time: each call is told how the previous instant was judged.
            prev = None
            for i, kf in enumerate(kfs):
                self._check_stop()
                self._cur_frac = 0.08 + 0.85 * (i / total)
                progress("llm", self._cur_frac, f"情绪标注 {i + 1}/{total}（纯文本 · 请求中…）")
                results[i] = self._one_keyframe(kf, global_info, i, has_images=False, prev=prev)
                prev = prev_summary(results[i], kf["t"])
                self._cur_frac = 0.08 + 0.85 * ((i + 1) / total)
                progress("llm", self._cur_frac, f"情绪标注 {i + 1}/{total}（纯文本）")
            return results
        concurrency = max(1, int(self.cfg["llm"].get("concurrency", 3)))
        # Free / flash tiers rate-limit aggressive parallelism immediately (HTTP 429).
        if "flash" in (self.cfg["llm"].get("model") or "").lower():
            concurrency = 1
        if concurrency == 1:
            for i, kf in enumerate(kfs):
                self._check_stop()
                self._cur_frac = 0.08 + 0.85 * (i / total)
                progress("llm", self._cur_frac, f"正在标注关键帧 {i + 1}/{total}（t={kf['t']:.1f}s）…")
                results[i] = self._one_keyframe(kf, global_info, i)
                self._cur_frac = 0.08 + 0.85 * ((i + 1) / total)
                progress("llm", self._cur_frac, f"情绪标注 {i + 1}/{total}")
            return results
        done = 0
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(self._one_keyframe, kf, global_info, i): i for i, kf in enumerate(kfs)}
            for fut in as_completed(futures):
                if self.should_stop and self.should_stop():
                    for f in futures:
                        f.cancel()
                    raise CancelledError("已手动停止")
                i = futures[fut]
                results[i] = fut.result()
                done += 1
                self._cur_frac = 0.08 + 0.85 * (done / total)
                progress("llm", self._cur_frac, f"情绪标注 {done}/{total}")
        return results

    def _messages(self, kf, global_info, has_images=True, prev=None):
        return [
            {"role": "system", "content": self._system_prompt(has_images)},
            {"role": "user", "content": prompts.keyframe_user(kf, global_info, has_images, prev)},
        ]

    def _one_keyframe(self, kf, global_info, i, has_images=True, prev=None):
        messages = self._messages(kf, global_info, has_images, prev)
        images = self._images_for(kf) if has_images else []
        label = f"kf{i:02d}"
        res = None
        text = ""
        try:
            text = self._call(messages, images, 700, label)
            obj = extract_json(text)
            res = parse_keyframe(obj, kf.get("context"))
            if res is None:
                fix_msg = prompts.REPAIR_WEIGHTS if isinstance(obj, dict) else prompts.REPAIR
                repair = messages + [{"role": "assistant", "content": text[:3000]}, {"role": "user", "content": fix_msg}]
                # Text-only repair saves thousands of visual tokens and cuts latency drastically.
                res = parse_keyframe(extract_json(self._call(repair, [], 700, label + "-repair")), kf.get("context"))
            if res is None and has_images:
                # Last resort: the text cues alone still carry a lot.
                text_messages = self._messages(kf, global_info, False, prev)
                res = parse_keyframe(extract_json(self._call(text_messages, [], 700, label + "-text")), kf.get("context"))
        except CancelledError:
            raise
        except ContentFilterError as exc:
            # Gaming slang / profanity (e.g. "连杀", "哇操") triggers Zhipu 1301.
            # Retry with redacted transcript first, then with images + numeric cues only.
            for suffix, strip_all in (("-safe", False), ("-imgonly", True)):
                try:
                    safe_kf = _sanitize_kf(kf, strip_all=strip_all)
                    safe_g = _sanitize_global(global_info, strip_all=strip_all)
                    safe_msgs = self._messages(safe_kf, safe_g, has_images, prev)
                    safe_msgs[1]["content"] += _SAFE_OUTPUT_HINT
                    safe_imgs = images if has_images else []
                    obj = extract_json(self._call(safe_msgs, safe_imgs, 700, label + suffix))
                    res = parse_keyframe(obj, kf.get("context"))
                    if res is not None:
                        return res
                except CancelledError:
                    raise
                except ContentFilterError as exc2:
                    exc = exc2
                    continue
                except LLMError as exc2:
                    if "未配置" in str(exc2):
                        raise
                    exc = exc2
                    break
            self.errors[i] = str(exc)[:200]
        except LLMError as exc:
            if "未配置" in str(exc):
                raise
            self.errors[i] = str(exc)[:200]
        return res

    # ------------------------------------------------------------------ omni mode
    def _omni_frame_jpeg(self, kf, width=540, quality=82):
        """Load the crisp center frame of `kf`, resize to `width`, stamp timestamp badge."""
        if not self.job_dir:
            return None
        frames = kf.get("frames") or []
        if not frames:
            return None
        pick = frames[1] if len(frames) >= 3 else frames[0]
        p = self.job_dir / pick["path"]
        if not p.exists():
            return None
        try:
            import cv2
            from studio import probe
        except Exception:  # noqa: BLE001
            return p.read_bytes()
        img = probe.read_image(p)
        if img is None:
            return None
        h = max(32, int(round(img.shape[0] * width / max(1, img.shape[1]))))
        small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        box = kf.get("_box")
        box_b = kf.get("_box_b")

        def _draw_box(b, bgr, tag=None):
            if not b or len(b) != 4:
                return
            bx, by, bw, bh = [float(v) for v in b]
            x1 = max(0, min(width - 1, int(round(bx * width))))
            y1 = max(0, min(h - 1, int(round(by * h))))
            x2 = max(x1 + 1, min(width - 1, int(round((bx + bw) * width))))
            y2 = max(y1 + 1, min(h - 1, int(round((by + bh) * h))))
            cv2.rectangle(small, (x1, y1), (x2, y2), bgr, 2)
            if tag:
                ly = max(14, y1 - 3)
                cv2.rectangle(small, (x1, ly - 13), (x1 + 18, ly + 2), bgr, -1)
                cv2.putText(small, tag, (x1 + 4, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 18, 25), 1, cv2.LINE_AA)

        _draw_box(box, (128, 222, 74), "A" if box_b is not None or kf.get("_dual") else None)
        _draw_box(box_b, (248, 189, 56), "B")
        stamped = _badge(cv2, small, f"t={float(kf['t']):.2f}s")
        ok, buf = cv2.imencode(".jpg", stamped, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def _group_omni_windows(self, kfs, max_span=20.0, max_count=6):
        windows, cur = [], []
        for i, kf in enumerate(kfs):
            if cur:
                span = float(kf["t"]) - float(cur[0][1]["t"])
                gap = float(kf["t"]) - float(cur[-1][1]["t"])
                if len(cur) >= max_count or span > max_span or (len(cur) >= 3 and gap > 10.0):
                    windows.append(cur)
                    cur = []
            cur.append((i, kf))
        if cur:
            windows.append(cur)
        return windows

    def _one_omni_window(self, video_path, duration, w_idx, batch, progress=None):
        from studio import probe

        kfs = [kf for _, kf in batch]
        t0 = max(0.0, float(kfs[0]["t"]) - 1.2)
        t1 = min(float(duration), float(kfs[-1]["t"]) + 1.2)
        rt = is_realtime_model(self.cfg["llm"].get("model", ""))
        mp3, pcm = b"", b""
        try:
            if rt:
                pcm = probe.extract_audio_pcm(video_path, t0, t1)
            else:
                mp3 = probe.extract_audio_mp3(video_path, t0, t1)
        except Exception:  # noqa: BLE001
            mp3, pcm = b"", b""
        imgs = []
        valid_pairs = []
        for orig_i, kf in batch:
            jb = self._omni_frame_jpeg(kf, width=480 if rt else 540, quality=76 if rt else 82)
            if jb:
                imgs.append(jb)
                valid_pairs.append((orig_i, kf))
        if not valid_pairs:
            return {}, "", None
        kfs_ok = [kf for _, kf in valid_pairs]
        img_ts = [float(kf["t"]) for kf in kfs_ok]
        has_audio = bool(pcm if rt else mp3)
        label = f"omni{w_idx:02d}"
        messages = [
            {"role": "system", "content": prompts.omni_batch_system()},
            {"role": "user", "content": prompts.omni_batch_user(kfs_ok, t0, t1, has_audio=has_audio)},
        ]
        obj = None
        rt_asr = None
        try:
            if rt:
                resp = self._call_full(messages, imgs, 2200, label, pcm=pcm, image_times=img_ts, window_t0=t0)
                text = resp["text"]
                if resp.get("realtime_asr"):
                    rt_asr = {"t0": round(t0, 2), "t1": round(t1, 2), **resp["realtime_asr"]}
            else:
                text = self._call(messages, imgs, 2200, label, audio=mp3 or None, stream=True)
            obj = extract_json(text)
            if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
                repair = messages + [{"role": "assistant", "content": text[:4000]}, {"role": "user", "content": prompts.REPAIR}]
                obj = extract_json(self._call(repair, [], 2200, label + "-repair", stream=True))
        except CancelledError:
            raise
        except ContentFilterError:
            safe_msgs = [
                {"role": "system", "content": prompts.omni_batch_system()},
                {"role": "user", "content": prompts.omni_batch_user(kfs_ok, t0, t1, has_audio=has_audio) + _SAFE_OUTPUT_HINT},
            ]
            try:
                if rt:
                    resp = self._call_full(safe_msgs, imgs, 2200, label + "-safe", pcm=pcm, image_times=img_ts, window_t0=t0)
                    obj = extract_json(resp["text"])
                    if resp.get("realtime_asr"):
                        rt_asr = {"t0": round(t0, 2), "t1": round(t1, 2), **resp["realtime_asr"]}
                else:
                    obj = extract_json(self._call(safe_msgs, imgs, 2200, label + "-safe", audio=mp3 or None, stream=True))
            except CancelledError:
                raise
            except LLMError as exc:
                if "未配置" in str(exc):
                    raise
                for orig_i, _ in valid_pairs:
                    self.errors[orig_i] = str(exc)[:200]
                return {}, "", rt_asr
        except LLMError as exc:
            if _is_fatal_config_error(str(exc)):
                hint = _model_hint(self.cfg["llm"].get("model", ""))
                raise LLMError(f"{exc}{hint}") from exc
            for orig_i, _ in valid_pairs:
                self.errors[orig_i] = str(exc)[:200]
            return {}, "", rt_asr

        if not isinstance(obj, dict):
            for orig_i, _ in valid_pairs:
                self.errors[orig_i] = "Omni 窗口返回无法解析为 JSON"
            return {}, "", rt_asr
        scene = str(obj.get("scene") or "").strip()
        raw_items = obj.get("items") if isinstance(obj.get("items"), list) else []
        out = {}
        used = set()
        # Greedy nearest-timestamp match (1-to-1 within 2.0 s).
        for pos, (orig_i, kf) in enumerate(valid_pairs):
            kt = float(kf["t"])
            best_j, best_d = None, 1e9
            for j, it in enumerate(raw_items):
                if j in used or not isinstance(it, dict):
                    continue
                try:
                    dt = abs(float(it.get("t")) - kt)
                except (TypeError, ValueError):
                    continue
                if dt < best_d and dt <= 2.0:
                    best_d, best_j = dt, j
            if best_j is not None:
                parsed = parse_keyframe(raw_items[best_j], kf.get("context"))
                if parsed is not None:
                    if rt_asr and rt_asr.get("emotion"):
                        parsed["audio_emotion"] = rt_asr["emotion"]
                    out[orig_i] = parsed
                    used.add(best_j)
        # Positional fallback if count matches or leftover items align.
        if len(raw_items) == len(valid_pairs):
            for pos, (orig_i, kf) in enumerate(valid_pairs):
                if orig_i in out or pos in used or not isinstance(raw_items[pos], dict):
                    continue
                parsed = parse_keyframe(raw_items[pos], kf.get("context"))
                if parsed is not None:
                    if rt_asr and rt_asr.get("emotion"):
                        parsed["audio_emotion"] = rt_asr["emotion"]
                    out[orig_i] = parsed
                    used.add(pos)
        for orig_i, _ in valid_pairs:
            if orig_i not in out:
                self.errors[orig_i] = "Omni 窗口缺少该关键帧输出"
        return out, scene, rt_asr

    def run_omni_keyframes(self, video_path, kfs, faces, progress=None):
        progress = progress or (lambda *a: None)
        self.vision = True
        self._bind_progress(progress)
        self._check_stop()
        windows = self._group_omni_windows(kfs)
        total = max(1, len(windows))
        duration = float(faces.get("duration") or 0.0)
        results = [None] * len(kfs)
        scenes = [None] * len(windows)
        rt_asrs = [None] * len(windows)
        progress("llm", 0.04, f"音视频 Omni 分析：{len(kfs)} 帧分为 {len(windows)} 个原音频窗口…")
        concurrency = min(2, max(1, int(self.cfg["llm"].get("concurrency", 2))))
        done = 0
        if concurrency == 1:
            for w_idx, batch in enumerate(windows):
                self._check_stop()
                self._cur_frac = 0.05 + 0.85 * (w_idx / total)
                res_map, sc, rt_asr = self._one_omni_window(video_path, duration, w_idx, batch, progress)
                for orig_i, val in res_map.items():
                    results[orig_i] = val
                scenes[w_idx] = sc
                rt_asrs[w_idx] = rt_asr
                done += 1
                self._cur_frac = 0.05 + 0.85 * (done / total)
                progress("llm", self._cur_frac, f"音视频标注 {done}/{total} 窗口")
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(self._one_omni_window, video_path, duration, w_idx, batch, progress): w_idx
                        for w_idx, batch in enumerate(windows)}
                try:
                    for fut in as_completed(futs):
                        if self.should_stop and self.should_stop():
                            for f in futs:
                                f.cancel()
                            raise CancelledError("已手动停止")
                        w_idx = futs[fut]
                        res_map, sc, rt_asr = fut.result()
                        for orig_i, val in res_map.items():
                            results[orig_i] = val
                        scenes[w_idx] = sc
                        rt_asrs[w_idx] = rt_asr
                        done += 1
                        self._cur_frac = 0.05 + 0.85 * (done / total)
                        progress("llm", self._cur_frac, f"音视频标注 {done}/{total} 窗口")
                except Exception:
                    for f in futs:
                        f.cancel()
                    raise
        self.omni_scenes = [s for s in scenes if s]
        self.omni_asr = [r for r in rt_asrs if r]
        failed = sorted(self.errors)
        if failed and len(failed) < len(kfs):
            self._check_stop()
            progress("llm", 0.90, f"Omni 窗口漏掉 {len(failed)} 帧，自动单帧补跑…")
            for n, orig_i in enumerate(failed):
                self._check_stop()
                self.errors.pop(orig_i, None)
                res_map, sc, rt_asr = self._one_omni_window(video_path, duration, 900 + n, [(orig_i, kfs[orig_i])], progress)
                if orig_i in res_map:
                    results[orig_i] = res_map[orig_i]
                if sc and sc not in self.omni_scenes:
                    self.omni_scenes.append(sc)
                if rt_asr:
                    self.omni_asr.append(rt_asr)
        return results

    def run_omni_global(self, faces, kfs, results, asr, progress=None):
        """Build accurate global title/summary/chapters from Omni's verified audio quotes + overview watermark."""
        progress = progress or (lambda *a: None)
        self._cur_frac = 0.92
        self._bind_progress(progress)
        self._check_stop()
        progress("llm", 0.92, "基于原音频听写生成全片标题与章节…")
        overview = self._overview_image()
        messages = [
            {"role": "system", "content": prompts.GLOBAL_SYSTEM},
            {"role": "user", "content": prompts.omni_global_user(
                faces, kfs, results, self.omni_scenes,
                has_overview=bool(overview), rt_asr=self.omni_asr,
            )},
        ]
        obj = None
        try:
            obj = extract_json(self._call(messages, overview, 1200, "omni-global", stream=True))
            if obj is None:
                obj = extract_json(self._call(messages, [], 1200, "omni-global-text", stream=True))
        except CancelledError:
            raise
        except LLMError:
            obj = None
        info = parse_global(obj, faces)
        if not info["chapters"]:
            info["chapters"] = fallback_chapters(asr, faces)
        if not info["title"]:
            info["title"] = Path(faces["video"]).stem
        progress("llm", 0.98, f"全局总结完成：《{info['title']}》")
        return info

    def _one_omni_dual_window(self, video_path, duration, w_idx, batch, progress=None):
        from studio import probe

        kfs = [kf for _, kf in batch]
        t0 = max(0.0, float(kfs[0]["t"]) - 1.2)
        t1 = min(float(duration), float(kfs[-1]["t"]) + 1.2)
        rt = is_realtime_model(self.cfg["llm"].get("model", ""))
        mp3, pcm = b"", b""
        try:
            if rt:
                pcm = probe.extract_audio_pcm(video_path, t0, t1)
            else:
                mp3 = probe.extract_audio_mp3(video_path, t0, t1)
        except Exception:  # noqa: BLE001
            mp3, pcm = b"", b""
        imgs = []
        valid_pairs = []
        for orig_i, kf in batch:
            kf_d = {**kf, "_dual": True}
            jb = self._omni_frame_jpeg(kf_d, width=480 if rt else 540, quality=76 if rt else 82)
            if jb:
                imgs.append(jb)
                valid_pairs.append((orig_i, kf))
        if not valid_pairs:
            return {}, {}, "", None
        kfs_ok = [kf for _, kf in valid_pairs]
        img_ts = [float(kf["t"]) for kf in kfs_ok]
        has_audio = bool(pcm if rt else mp3)
        label = f"omniD{w_idx:02d}"
        messages = [
            {"role": "system", "content": prompts.omni_dual_batch_system()},
            {"role": "user", "content": prompts.omni_dual_batch_user(kfs_ok, t0, t1, has_audio=has_audio)},
        ]
        obj, rt_asr = None, None
        try:
            if rt:
                resp = self._call_full(messages, imgs, 3400, label, pcm=pcm, image_times=img_ts, window_t0=t0)
                text = resp["text"]
                if resp.get("realtime_asr"):
                    rt_asr = {"t0": round(t0, 2), "t1": round(t1, 2), **resp["realtime_asr"]}
            else:
                text = self._call(messages, imgs, 3400, label, audio=mp3 or None, stream=True)
            obj = extract_json(text)
            if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
                repair = messages + [{"role": "assistant", "content": text[:4000]}, {"role": "user", "content": prompts.REPAIR}]
                obj = extract_json(self._call(repair, [], 3400, label + "-repair", stream=True))
        except CancelledError:
            raise
        except ContentFilterError:
            safe_msgs = [
                {"role": "system", "content": prompts.omni_dual_batch_system()},
                {"role": "user", "content": prompts.omni_dual_batch_user(kfs_ok, t0, t1, has_audio=has_audio) + _SAFE_OUTPUT_HINT},
            ]
            try:
                if rt:
                    resp = self._call_full(safe_msgs, imgs, 3400, label + "-safe", pcm=pcm, image_times=img_ts, window_t0=t0)
                    obj = extract_json(resp["text"])
                    if resp.get("realtime_asr"):
                        rt_asr = {"t0": round(t0, 2), "t1": round(t1, 2), **resp["realtime_asr"]}
                else:
                    obj = extract_json(self._call(safe_msgs, imgs, 3400, label + "-safe", audio=mp3 or None, stream=True))
            except CancelledError:
                raise
            except LLMError as exc:
                if "未配置" in str(exc):
                    raise
                for orig_i, _ in valid_pairs:
                    self.errors[orig_i] = str(exc)[:200]
                    self.errors_b[orig_i] = str(exc)[:200]
                return {}, {}, "", rt_asr
        except LLMError as exc:
            if _is_fatal_config_error(str(exc)):
                hint = _model_hint(self.cfg["llm"].get("model", ""))
                raise LLMError(f"{exc}{hint}") from exc
            for orig_i, _ in valid_pairs:
                self.errors[orig_i] = str(exc)[:200]
                self.errors_b[orig_i] = str(exc)[:200]
            return {}, {}, "", rt_asr

        if not isinstance(obj, dict):
            for orig_i, _ in valid_pairs:
                self.errors[orig_i] = "Omni 双人窗口返回无法解析为 JSON"
                self.errors_b[orig_i] = "Omni 双人窗口返回无法解析为 JSON"
            return {}, {}, "", rt_asr

        scene = str(obj.get("scene") or "").strip()
        raw_items = obj.get("items") if isinstance(obj.get("items"), list) else []
        out_a, out_b, used = {}, {}, set()

        def _parse_slot(it, slot, kf):
            sub = it.get(slot) or it.get(slot.lower())
            if not isinstance(sub, dict):
                return None
            p = parse_keyframe(sub, kf.get("context"))
            if p is not None and rt_asr and rt_asr.get("emotion"):
                p["audio_emotion"] = rt_asr["emotion"]
            return p

        for pos, (orig_i, kf) in enumerate(valid_pairs):
            kt = float(kf["t"])
            best_j, best_d = None, 1e9
            for j, it in enumerate(raw_items):
                if j in used or not isinstance(it, dict):
                    continue
                try:
                    dt = abs(float(it.get("t")) - kt)
                except (TypeError, ValueError):
                    continue
                if dt < best_d and dt <= 2.0:
                    best_d, best_j = dt, j
            if best_j is not None:
                pa = _parse_slot(raw_items[best_j], "A", kf)
                pb = _parse_slot(raw_items[best_j], "B", kf)
                if pa is not None:
                    out_a[orig_i] = pa
                if pb is not None:
                    out_b[orig_i] = pb
                used.add(best_j)
        if len(raw_items) == len(valid_pairs):
            for pos, (orig_i, kf) in enumerate(valid_pairs):
                if pos in used or not isinstance(raw_items[pos], dict):
                    continue
                if orig_i not in out_a:
                    pa = _parse_slot(raw_items[pos], "A", kf)
                    if pa is not None:
                        out_a[orig_i] = pa
                if orig_i not in out_b:
                    pb = _parse_slot(raw_items[pos], "B", kf)
                    if pb is not None:
                        out_b[orig_i] = pb
                used.add(pos)
        for orig_i, _ in valid_pairs:
            if orig_i not in out_a:
                self.errors[orig_i] = "Omni 双人窗口缺少人物 A 输出"
            if orig_i not in out_b:
                self.errors_b[orig_i] = "Omni 双人窗口缺少人物 B 输出"
        return out_a, out_b, scene, rt_asr

    def run_omni_dual_keyframes(self, video_path, kfs, faces, progress=None):
        progress = progress or (lambda *a: None)
        self.vision = True
        self._bind_progress(progress)
        self._check_stop()
        windows = self._group_omni_windows(kfs)
        total = max(1, len(windows))
        duration = float(faces.get("duration") or 0.0)
        res_a = [None] * len(kfs)
        res_b = [None] * len(kfs)
        scenes = [None] * len(windows)
        rt_asrs = [None] * len(windows)
        progress("llm", 0.04, f"双人音视频 Omni 分析：{len(kfs)} 帧分为 {len(windows)} 个窗口（绿框 A / 蓝框 B）…")
        concurrency = min(2, max(1, int(self.cfg["llm"].get("concurrency", 2))))
        done = 0
        if concurrency == 1:
            for w_idx, batch in enumerate(windows):
                self._check_stop()
                self._cur_frac = 0.05 + 0.85 * (w_idx / total)
                oa, ob, sc, rt_asr = self._one_omni_dual_window(video_path, duration, w_idx, batch, progress)
                for oi, v in oa.items():
                    res_a[oi] = v
                for oi, v in ob.items():
                    res_b[oi] = v
                scenes[w_idx] = sc
                rt_asrs[w_idx] = rt_asr
                done += 1
                self._cur_frac = 0.05 + 0.85 * (done / total)
                progress("llm", self._cur_frac, f"双人音视频标注 {done}/{total} 窗口")
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = {pool.submit(self._one_omni_dual_window, video_path, duration, w_idx, batch, progress): w_idx
                        for w_idx, batch in enumerate(windows)}
                try:
                    for fut in as_completed(futs):
                        if self.should_stop and self.should_stop():
                            for f in futs:
                                f.cancel()
                            raise CancelledError("已手动停止")
                        w_idx = futs[fut]
                        oa, ob, sc, rt_asr = fut.result()
                        for oi, v in oa.items():
                            res_a[oi] = v
                        for oi, v in ob.items():
                            res_b[oi] = v
                        scenes[w_idx] = sc
                        rt_asrs[w_idx] = rt_asr
                        done += 1
                        self._cur_frac = 0.05 + 0.85 * (done / total)
                        progress("llm", self._cur_frac, f"双人音视频标注 {done}/{total} 窗口")
                except Exception:
                    for f in futs:
                        f.cancel()
                    raise
        self.omni_scenes = [s for s in scenes if s]
        self.omni_asr = [r for r in rt_asrs if r]
        # Single-frame retry for any index missing A or B (skip if every frame failed).
        missed = sorted(set(self.errors) | set(self.errors_b))
        if missed and len(missed) < len(kfs):
            self._check_stop()
            progress("llm", 0.90, f"双人窗口漏掉 {len(missed)} 帧，自动单帧补跑…")
            for n, orig_i in enumerate(missed):
                self._check_stop()
                self.errors.pop(orig_i, None)
                self.errors_b.pop(orig_i, None)
                oa, ob, sc, rt_asr = self._one_omni_dual_window(video_path, duration, 900 + n, [(orig_i, kfs[orig_i])], progress)
                if orig_i in oa and res_a[orig_i] is None:
                    res_a[orig_i] = oa[orig_i]
                if orig_i in ob and res_b[orig_i] is None:
                    res_b[orig_i] = ob[orig_i]
                if sc and sc not in self.omni_scenes:
                    self.omni_scenes.append(sc)
                if rt_asr:
                    self.omni_asr.append(rt_asr)
        return res_a, res_b

    def run_omni_dual_global(self, faces, kfs, res_a, res_b, asr, progress=None):
        progress = progress or (lambda *a: None)
        self._cur_frac = 0.92
        self._bind_progress(progress)
        self._check_stop()
        progress("llm", 0.92, "基于双人互动记录生成全片标题与章节…")
        overview = self._overview_image()
        messages = [
            {"role": "system", "content": prompts.GLOBAL_SYSTEM},
            {"role": "user", "content": prompts.omni_dual_global_user(
                faces, kfs, res_a, res_b, self.omni_scenes,
                has_overview=bool(overview), rt_asr=self.omni_asr,
            )},
        ]
        obj = None
        try:
            obj = extract_json(self._call(messages, overview, 1200, "omniD-global", stream=True))
            if obj is None:
                obj = extract_json(self._call(messages, [], 1200, "omniD-global-text", stream=True))
        except CancelledError:
            raise
        except LLMError:
            obj = None
        info = parse_global(obj, faces)
        if not info["chapters"]:
            info["chapters"] = fallback_chapters(asr, faces)
        if not info["title"]:
            info["title"] = Path(faces["video"]).stem
        progress("llm", 0.98, f"全局总结完成：《{info['title']}》")
        return info

    # -------------------------------------------------------------------- pass C
    def calibrate_keyframes(self, kfs, results, global_info, progress=None):
        """Lightweight single text-only review pass across all keyframes.

        Re-calibrates relative drama levels, softens 100% monocultures on mild
        moments, catches obvious emotion inversions, and removes repeated cliches.
        Returns the number of keyframes updated (0 if disabled, skipped, or failed).
        """
        if not self.cfg["llm"].get("calibrate", True):
            return 0
        ok_indices = [i for i, r in enumerate(results) if r and r.get("scores")]
        if len(ok_indices) < 4:
            return 0
        progress = progress or (lambda *a: None)
        self._check_stop()
        self._cur_frac = 0.96
        self._bind_progress(progress)
        progress("llm", 0.96, f"全片情绪曲线校准（{len(ok_indices)} 帧）…")
        messages = [
            {"role": "system", "content": prompts.calibrate_system()},
            {"role": "user", "content": prompts.calibrate_user(kfs, results, global_info)},
        ]
        try:
            max_tok = max(1800, min(4000, len(ok_indices) * 55))
            text = self._call(messages, [], max_tok, "calibrate")
        except CancelledError:
            raise
        except LLMError:
            return 0
        obj = extract_json(text)
        updates = obj.get("updates") if isinstance(obj, dict) else None
        if not isinstance(updates, list):
            return 0
        changed = 0
        for u in updates:
            if not isinstance(u, dict):
                continue
            try:
                idx = int(u.get("idx"))
            except (TypeError, ValueError):
                continue
            if idx < 0 or idx >= len(results) or not results[idx]:
                continue
            cur = dict(results[idx])
            touched = False
            if u.get("weights") is not None:
                w = weights_from(u["weights"])
                if w:
                    cur["scores"] = dimensions.normalize_100(w)
                    touched = True
            if u.get("drama") is not None:
                try:
                    cur["drama"] = max(0, min(100, int(round(float(u["drama"])))))
                    touched = True
                except (TypeError, ValueError):
                    pass
            if isinstance(u.get("comment"), str) and u["comment"].strip():
                cur["comment"] = " ".join(u["comment"].split())[:60]
                touched = True
            if touched:
                results[idx] = cur
                changed += 1
        if changed:
            progress("llm", 0.99, f"全片校准完成：优化 {changed} 个关键帧")
        return changed


def _badge(cv2, img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (max(82, len(text) * 11 + 12), 24), (11, 13, 17), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (241, 245, 249), 1)
    return out


def _compose_motion_strip(paths, frame_items, tile_w=None):
    """Compose [prev, curr, next] into an asymmetric panel keeping `curr` crisp.

    - Landscape (W >= H): large `curr` (640px wide) on top, small `prev | next`
      (320px each) underneath -> ~640x540, sharp subtitles.
    - Portrait  (H > W):  large `curr` (480px wide) on left, small `prev / next`
      (240px each) stacked on right -> ~720x853, sharp subtitles and compact ratio.
    """
    try:
        import cv2
        import numpy as np
        from studio import probe
    except Exception:  # noqa: BLE001
        return None
    loaded = []
    for idx, p in enumerate(paths):
        img = probe.read_image(p)
        if img is None:
            continue
        tt = frame_items[idx]["t"] if idx < len(frame_items) and "t" in frame_items[idx] else 0.0
        loaded.append((img, f"{tt:.2f}s"))
    if len(loaded) < 2:
        return None
    if len(loaded) == 2:
        w_each = 480
        h_each = max(32, int(round(loaded[0][0].shape[0] * w_each / max(1, loaded[0][0].shape[1]))))
        panel = np.hstack([_badge(cv2, cv2.resize(im, (w_each, h_each), interpolation=cv2.INTER_AREA), lbl) for im, lbl in loaded])
        ok, buf = cv2.imencode(".jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None

    (im_prev, l_prev), (im_curr, l_curr), (im_next, l_next) = loaded[0], loaded[1], loaded[2]
    H0, W0 = im_curr.shape[:2]
    portrait = H0 > W0
    if portrait:
        cw = 480
        ch = max(64, int(round(H0 * cw / max(1, W0))))
        if ch % 2 == 1:
            ch += 1
        sw, sh = cw // 2, ch // 2
        curr = _badge(cv2, cv2.resize(im_curr, (cw, ch), interpolation=cv2.INTER_AREA), f"{l_curr} *")
        side_top = _badge(cv2, cv2.resize(im_prev, (sw, sh), interpolation=cv2.INTER_AREA), l_prev)
        side_bot = _badge(cv2, cv2.resize(im_next, (sw, sh), interpolation=cv2.INTER_AREA), l_next)
        panel = np.hstack([curr, np.vstack([side_top, side_bot])])
    else:
        cw = 640
        ch = max(48, int(round(H0 * cw / max(1, W0))))
        sw = cw // 2
        sh = max(32, int(round(ch / 2)))
        curr = _badge(cv2, cv2.resize(im_curr, (cw, ch), interpolation=cv2.INTER_AREA), f"{l_curr} *")
        bot_l = _badge(cv2, cv2.resize(im_prev, (sw, sh), interpolation=cv2.INTER_AREA), l_prev)
        bot_r = _badge(cv2, cv2.resize(im_next, (sw, sh), interpolation=cv2.INTER_AREA), l_next)
        panel = np.vstack([curr, np.hstack([bot_l, bot_r])])
    ok, buf = cv2.imencode(".jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return buf.tobytes() if ok else None


def fallback_chapters(asr, faces, max_chapters=8):
    content = min(faces["outro_start"], faces["duration"])
    segs = [s for s in (asr.get("segments") or []) if s["start"] < content]
    if not segs:
        return [{"t": 0.0, "label": "全片", "tag": ""}]
    step = max(1, len(segs) // max_chapters)
    chapters, last_t = [], -10.0
    for s in segs[::step]:
        if s["start"] - last_t < 2.0:
            continue
        chapters.append({"t": round(s["start"], 2), "label": s["text"][:5], "tag": s["text"][:12]})
        last_t = s["start"]
    if chapters:
        chapters[0]["t"] = 0.0
    return chapters


class MockAnalyzer(Analyzer):
    """Offline stand-in: same interface, heuristic answers derived from the keyframe cues."""

    def __init__(self, cfg, job_dir=None, should_stop=None):
        super().__init__(cfg, client=_NoClient(), job_dir=job_dir, should_stop=should_stop)

    @property
    def vision_label(self):
        return "mock"

    def supports_images(self):
        return False

    def run_global(self, faces, asr, progress=None):
        (progress or (lambda *a: None))("llm", 0.0, "（模拟）全局理解")
        segs = [s for s in (asr.get("segments") or []) if s["start"] < min(faces["outro_start"], faces["duration"])]
        return {
            "title": Path(faces["video"]).stem[:16] + " · 模拟标注",
            "subtitle": "（离线模拟数据，用于测试流程；配置 API Key 后为真实结果）",
            "author": "",
            "summary": "（模拟）" + (asr.get("text") or "无台词")[:100],
            "chapters": fallback_chapters(asr, faces),
            "stage_labels": {"cut": "切镜转场", "freeze": "画面定格", "outro": "片尾页 · 已暂停采样"},
        }

    def _one_keyframe(self, kf, global_info, i, has_images=False, prev=None):
        c = kf["context"]
        seg = c.get("segment") or {}
        text = seg.get("text", "")
        z = c.get("audio_z") or 0.0
        yd = abs(c.get("yaw_delta_1p5s") or 0.0)
        if not text:
            w = {"speechless": 35, "helpless": 25, "calm": 20, "amused": 10}
        elif z >= 2.0:
            w = {"outburst": 45, "angry": 30, "annoyed": 10, "skeptical": 8, "amused": 4}
        elif z >= 1.0:
            w = {"angry": 35, "annoyed": 25, "skeptical": 20, "helpless": 10, "amused": 5}
        elif yd >= 0.3:
            w = {"skeptical": 30, "shock": 15, "angry": 25, "annoyed": 15, "speechless": 8}
        elif any(k in text for k in ("?", "？", "你不是", "这是啥", "咋")):
            w = {"skeptical": 45, "annoyed": 20, "shock": 15, "angry": 12, "amused": 5}
        else:
            w = {"disdain": 30, "annoyed": 25, "helpless": 15, "calm": 12, "focused": 8, "amused": 5}
        from studio.dimensions import normalize_100
        return {
            "scores": normalize_100(w),
            "drama": int(max(10, min(100, 20 + z * 15 + yd * 30))),
            "comment": "（模拟）" + (text[:26] if text else "画面停顿，没有台词"),
            "quote": text or "（无台词）",
            "face": "模拟数据 · 眉眼线索占位 · 嘴型占位",
            "voice": f"音量 z={z:.1f} · 语速占位 · 语气占位",
            "buddy": "模拟：旁边的人在看",
        }


class _NoClient:
    usage_log = []

    def chat(self, *a, **k):
        raise LLMError("MockAnalyzer 不调用模型")
