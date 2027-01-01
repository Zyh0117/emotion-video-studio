"""Speech transcription: local faster-whisper by default, an OpenAI-compatible
/audio/transcriptions endpoint as an alternative. Also derives the loudness curve
the keyframe sampler uses to find emotional peaks.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from studio import config, features, probe

ZH_PROMPT = "以下是普通话的句子，使用简体中文和标点符号。"
_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf，。！？、；：“”‘’（）《》…—]")
_CJK_SPACE = re.compile(r"(?<=[\u4e00-\u9fff\u3400-\u4dbf，。！？、；：“”‘’（）《》])\s+(?=[\u4e00-\u9fff\u3400-\u4dbf，。！？、；：“”‘’（）《》])")


def prepare_env(cfg):
    """Must run before faster_whisper / huggingface_hub are first imported."""
    endpoint = cfg["asr"].get("hf_endpoint")
    if endpoint:
        os.environ.setdefault("HF_ENDPOINT", endpoint)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows without Developer Mode
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def clean_text(text):
    text = (text or "").strip()
    text = _CJK_SPACE.sub("", text)
    return " ".join(text.split())


def _should_skip_whisper(cfg):
    asr_cfg = cfg.get("asr") or {}
    provider = str(asr_cfg.get("provider") or "local").lower()
    if provider == "skip":
        return True
    if provider == "auto":
        llm = cfg.get("llm") or {}
        model = str(llm.get("model") or "").lower()
        audio_mode = str(llm.get("audio_mode") or "auto").lower()
        return audio_mode == "on" or (audio_mode == "auto" and "omni" in model)
    return False


def transcribe(video_path, job_dir, cfg, progress=None, should_stop=None):
    """Writes asr.json next to the other job artifacts and returns it."""
    progress = progress or (lambda *a: None)
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    asr_cfg = cfg["asr"]
    duration = probe.video_meta(video_path)["duration"]

    progress("asr", 0.02, "解码音频…")
    audio = probe.load_audio(video_path)
    energy = probe.audio_energy(audio)

    if _should_skip_whisper(cfg):
        result = {"provider": "skip", "model": "", "language": asr_cfg.get("language") or "", "segments": []}
    elif asr_cfg.get("provider") == "api":
        result = _transcribe_api(video_path, duration, cfg, progress)
    else:
        result = _transcribe_local(audio, duration, asr_cfg, progress, should_stop=should_stop)

    out = {
        "provider": result["provider"], "model": result["model"],
        "language": result.get("language") or asr_cfg.get("language") or "zh",
        "segments": result["segments"],
        "text": clean_text(" ".join(s["text"] for s in result["segments"])),
        "energy": energy,
        "duration": round(duration, 3),
    }
    features.add_prosody(out, audio)   # pitch / energy contours, pauses, rate, confidence
    with open(job_dir / "asr.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    if result["provider"] == "skip":
        progress("asr", 1.0, "已跳过本地转写（仅保留音频能量与韵律供关键帧采样）")
    else:
        progress("asr", 1.0, f"转写完成：{len(out['segments'])} 句")
    return out


# ------------------------------------------------------------------------ local
def _transcribe_local(audio, duration, asr_cfg, progress, should_stop=None):
    prepare_env({"asr": asr_cfg})
    from faster_whisper import WhisperModel  # lazy: heavy import

    model_name = asr_cfg.get("model") or "small"
    model_dir = config.MODELS_DIR / "whisper"
    model_dir.mkdir(parents=True, exist_ok=True)
    progress("asr", 0.05, f"加载 Whisper 模型 {model_name}（首次需下载）…")
    t_load = time.time()
    threads = max(2, min(int(asr_cfg.get("cpu_threads", 12)), os.cpu_count() or 4))
    model = WhisperModel(model_name, device="cpu", compute_type="int8",
                         download_root=str(model_dir), cpu_threads=threads)
    progress("asr", 0.12, f"模型就绪（{time.time() - t_load:.1f}s），开始转写…")

    language = (asr_cfg.get("language") or "").strip() or None
    prompt = None
    if language is None:
        # Auto-detect on the loudest 30s window so ZH_PROMPT still triggers for Chinese
        # videos (without it Whisper often emits Traditional Chinese + breaks Simplified regexes).
        detected = _detect_language(model, audio)
        if detected:
            language = detected[0] if detected[1] >= 0.7 else None
            if detected[0] == "zh" and detected[1] >= 0.5:
                prompt = ZH_PROMPT
    elif language.startswith("zh"):
        prompt = ZH_PROMPT
    segments, info = model.transcribe(
        audio, language=language, beam_size=int(asr_cfg.get("beam_size", 3)), word_timestamps=True,
        vad_filter=True, vad_parameters={"min_silence_duration_ms": 400},
        condition_on_previous_text=False,
        initial_prompt=prompt,
    )
    progress("asr", 0.15, "开始转写…")

    out_segments, last_pct = [], -1
    for seg in segments:
        if should_stop and should_stop():
            from studio.llm.client import CancelledError
            raise CancelledError("已手动停止")
        words = [{"word": w.word.strip(), "start": float(round(w.start, 3)), "end": float(round(w.end, 3)),
                  "prob": round(float(getattr(w, "probability", 1.0)), 3)} for w in (seg.words or [])]
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        out_segments.append({
            "start": float(round(seg.start, 3)), "end": float(round(seg.end, 3)),
            "text": clean_text(seg.text), "words": words, "no_speech_prob": round(no_speech, 3),
        })
        pct = int(15 + 85 * min(1.0, seg.end / max(duration, 0.1)))
        if pct != last_pct:
            progress("asr", pct / 100.0, f"转写 {seg.end:5.1f}s / {duration:.1f}s")
            last_pct = pct
    out_segments = filter_hallucinations(out_segments)
    out_segments = split_by_pauses(out_segments, float(asr_cfg.get("split_pause", 0.45)))
    if duration > 0 and (not out_segments):
        progress("asr", 0.95, "未检测到人声")
    return {"provider": "local", "model": model_name, "language": getattr(info, "language", language), "segments": out_segments}


def _detect_language(model, audio, sr=16000):
    """Pick the loudest 30 s slice and ask faster-whisper for (language, probability)."""
    if audio is None or len(audio) < sr // 2 or not hasattr(model, "detect_language"):
        return None
    win = 30 * sr
    chunk = audio
    if len(audio) > win:
        step = 5 * sr
        best_s, best_e = 0, -1.0
        for s in range(0, len(audio) - win + 1, step):
            seg = audio[s:s + win]
            e = float((seg ** 2).mean())
            if e > best_e:
                best_e, best_s = e, s
        chunk = audio[best_s:best_s + win]
    try:
        lang, prob, _ = model.detect_language(chunk)
        return (str(lang), float(prob)) if lang else None
    except Exception:  # noqa: BLE001 - fall back to Whisper's internal detection
        return None


_HALLUCINATION_RE = re.compile(
    r"(请不吝点赞|点赞.*订阅|订阅.*转发|转发.*打赏|字幕由.*提供|优优独播|Amara\.org|Thank(?:s| you) for watching|Please subscribe)",
    re.I,
)


def filter_hallucinations(segments):
    """Drop classic Whisper silence/BGM hallucinations and ultra-low-confidence garbage."""
    kept = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
        words = seg.get("words") or []
        probs = [float(w.get("prob", 1.0)) for w in words if w.get("prob") is not None]
        avg_prob = sum(probs) / len(probs) if probs else 1.0
        if _HALLUCINATION_RE.search(text):
            continue
        if no_speech > 0.72 and avg_prob < 0.55:
            continue
        if len(probs) >= 3 and avg_prob < 0.25:
            continue
        kept.append({k: v for k, v in seg.items() if k != "no_speech_prob"})
    return kept


def split_by_pauses(segments, min_gap):
    """Whisper segments can span many sentences; cut them at inter-word pauses."""
    out = []
    for seg in segments:
        words = seg.get("words") or []
        if len(words) < 2:
            out.append(seg)
            continue
        groups, cur = [], [words[0]]
        for w in words[1:]:
            if w["start"] - cur[-1]["end"] >= min_gap:
                groups.append(cur)
                cur = []
            cur.append(w)
        groups.append(cur)
        if len(groups) == 1:
            out.append(seg)
            continue
        for g in groups:
            text = clean_text(" ".join(w["word"] for w in g))
            if text:
                out.append({"start": g[0]["start"], "end": g[-1]["end"], "text": text, "words": g})
    return out


# -------------------------------------------------------------------------- api
def _multipart(fields, file_field, filename, data, mime="video/mp4"):
    boundary = "----studio" + uuid.uuid4().hex
    body = bytearray()

    def add(s):
        body.extend(s if isinstance(s, bytes) else s.encode("utf-8"))

    for name, value in fields:
        add(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n")
    add(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {mime}\r\n\r\n")
    body.extend(data)
    add(f"\r\n--{boundary}--\r\n")
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _transcribe_api(video_path, duration, cfg, progress):
    asr_cfg, llm_cfg = cfg["asr"], cfg["llm"]
    base = (asr_cfg.get("base_url") or llm_cfg.get("base_url") or "").rstrip("/")
    api_key = asr_cfg.get("api_key") or llm_cfg.get("api_key") or ""
    if not base or not api_key:
        raise RuntimeError("API 转写需要 asr.base_url（或 llm.base_url）和 API Key")
    model = asr_cfg.get("api_model") or ("glm-asr" if "bigmodel" in base else "whisper-1")
    data = Path(video_path).read_bytes()
    progress("asr", 0.2, f"上传音频到 {base.split('/')[2]} 转写…")
    body, ctype = _multipart(
        [("model", model), ("response_format", "verbose_json"), ("language", asr_cfg.get("language") or "zh"),
         ("timestamp_granularities[]", "segment"), ("timestamp_granularities[]", "word")],
        "file", Path(video_path).name, data,
    )
    req = urllib.request.Request(f"{base}/audio/transcriptions", data=body, method="POST",
                                 headers={"Content-Type": ctype, "Authorization": f"Bearer {api_key}"})
    last_err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                resp = json.loads(r.read())
            return {"provider": "api", "model": model, "language": resp.get("language"),
                    "segments": _segments_from_response(resp, duration)}
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:200]}"
            if exc.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = str(exc)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"API 转写失败：{last_err}")


def _segments_from_response(resp, duration):
    segs = []
    for s in resp.get("segments") or []:
        text = clean_text(s.get("text", ""))
        if text:
            segs.append({"start": round(float(s.get("start", 0)), 3), "end": round(float(s.get("end", 0)), 3), "text": text, "words": []})
    words = resp.get("words") or []
    if segs and words:
        for seg in segs:
            seg["words"] = [{"word": clean_text(w.get("word", "")), "start": round(float(w.get("start", 0)), 3),
                             "end": round(float(w.get("end", 0)), 3)} for w in words if seg["start"] <= float(w.get("start", 0)) < seg["end"]]
    if not segs:
        text = clean_text(resp.get("text", ""))
        if text:
            segs = [{"start": 0.0, "end": round(duration, 3), "text": text, "words": []}]
    return segs
