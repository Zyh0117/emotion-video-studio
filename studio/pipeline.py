"""End-to-end orchestration shared by the CLI and the web UI.

Stage A (local, free): face detection + person clustering, ASR, audio energy.
Selection: the user's box / person choice -> subject track.
Stage B (paid): keyframes -> LLM global pass -> per-keyframe pass -> emotion_data.json.
Finish: render the deck next to a copy of the video.
Every stage reports through `progress(stage, frac, message)`.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

from studio import asr, config, emotion_builder, features, keyframes, probe, tracking
from studio.llm.analyze import Analyzer, MockAnalyzer, _model_hint
from studio.llm.client import CancelledError, LLMError

_SAFE = re.compile(r"[^\w\-一-龥]+", re.U)


def safe_stem(name, limit=60):
    s = _SAFE.sub("_", Path(name).stem).strip("_") or "video"
    return s[:limit]


class Job:
    def __init__(self, video_path, job_id=None):
        self.video = Path(video_path).resolve()
        if not self.video.exists():
            raise FileNotFoundError(f"视频不存在: {self.video}")
        self.id = job_id or safe_stem(self.video.name)
        self.dir = config.JOBS_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "persons").mkdir(exist_ok=True)

    def path(self, name):
        return self.dir / name

    def load(self, name, default=None):
        p = self.path(name)
        if not p.exists():
            return default
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def save(self, name, data, compact=False):
        with open(self.path(name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, **({"separators": (",", ":")} if compact else {"indent": 1}))

    @property
    def output_dir(self):
        return config.OUTPUT_DIR / self.id


def _noop(*_a):
    pass


# ------------------------------------------------------------------------ stage A
def stage_a(job, cfg, progress=_noop, parallel=None, on_faces=None, should_stop=None):
    """Face pass, then transcription (parallel only if configured: both want all cores).

    `on_faces(faces)` fires as soon as the face pass is done, so a UI can offer
    subject selection while the transcript is still being computed.
    """
    asr.prepare_env(cfg)
    results, errors = {}, {}
    if parallel is None:
        parallel = bool(cfg.get("stage_a", {}).get("parallel", False))

    def run_faces():
        try:
            results["faces"] = tracking.analyze_faces(job.video, job.dir, cfg, lambda s, f, m: progress("faces", f, m), should_stop=should_stop)
            if on_faces and "faces" in results:
                on_faces(results["faces"])
        except CancelledError as exc:
            errors["cancelled"] = exc
        except Exception as exc:  # noqa: BLE001
            errors["faces"] = exc

    def run_asr():
        try:
            results["asr"] = asr.transcribe(job.video, job.dir, cfg, lambda s, f, m: progress("asr", f, m), should_stop=should_stop)
        except CancelledError as exc:
            errors["cancelled"] = exc
        except Exception as exc:  # noqa: BLE001
            errors["asr"] = exc

    if parallel:
        threads = [threading.Thread(target=run_faces, name="faces"), threading.Thread(target=run_asr, name="asr")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        run_faces()
        if "cancelled" not in errors and "faces" not in errors:
            run_asr()

    if "cancelled" in errors or (should_stop and should_stop()):
        raise CancelledError("已手动停止")
    if "faces" in errors:
        raise RuntimeError(f"人脸检测失败：{errors['faces']}") from errors["faces"]
    faces = results["faces"]
    if "asr" in results:
        transcript = results["asr"]
    else:
        # Transcription is optional: the LLM can still work from visuals and on-screen subtitles.
        transcript = {"provider": "none", "model": "", "language": "", "segments": [], "text": "",
                      "energy": [], "duration": faces["duration"], "error": str(errors["asr"])[:300]}
        job.save("asr.json", transcript)
    progress("faces", 1.0, f"检测到 {len(faces['tracks'])} 条轨迹，{len(faces['persons'])} 个人物")
    return {"faces": faces, "asr": transcript, "asr_error": transcript.get("error")}


# ---------------------------------------------------------------------- selection
def person_of_track(faces, track_id):
    for p in faces["persons"]:
        if track_id in p["tracks"]:
            return p
    return None


def selection_from_person(faces, person_id):
    for p in faces["persons"]:
        if p["id"] == int(person_id):
            return list(p["tracks"])
    return []


def match_box(faces, t, rect):
    """Match a user-drawn rectangle at time t. Returns a dict describing the hit."""
    dets = faces.get("detections") or []
    if not dets:
        return {"matched": False, "reason": "该视频没有检测到人脸"}
    row = min(dets, key=lambda d: abs(d[0] - t))
    if abs(row[0] - t) > 0.6:
        return {"matched": False, "reason": "此处没有检测数据"}
    det, how = tracking.match_box(row[1], rect)
    if det is None:
        return {"matched": False, "reason": "此处未检测到人脸，请拖到人物清晰的一帧再框", "t": row[0]}
    person = person_of_track(faces, det[6])
    return {
        "matched": True, "how": how, "t": row[0], "box": det[:4], "score": det[4], "track": det[6],
        "person": None if person is None else {"id": person["id"], "tracks": person["tracks"], "shots": person["shots"]},
    }


def auto_selection(faces):
    persons = [p for p in faces["persons"] if not p.get("minor")] or faces["persons"]
    return list(persons[0]["tracks"]) if persons else []


def apply_selection(job, faces, track_ids, cfg, progress=_noop):
    track = tracking.build_subject_track(faces, track_ids, cfg)
    job.save("track.json", track, compact=True)
    progress("select", 1.0, f"主角轨迹 {sum(1 for s in track['samples'] if s[1])} 帧")
    return track


# ------------------------------------------------------------------- keyframes / LLM
def plan_keyframes(job, faces, track, transcript, cfg, progress=_noop, should_stop=None):
    if not track.get("expr") and cfg.get("features", {}).get("expression", True):
        # Re-selecting the same person later reuses the pass: it is ~0.2 s per second of video.
        key = ",".join(map(str, sorted((track.get("subject") or {}).get("tracks") or [])))
        cache = job.load("expr_cache.json", {}) or {}
        if key and key in cache:
            track["expr"] = cache[key]
            progress("keyframes", 0.05, "本地表情识别（复用上次结果）")
        else:
            progress("keyframes", 0.05, "本地表情识别（FER+）…")
            expr = features.expression_pass(
                job.video, track, probe.video_meta(job.video),
                progress=lambda _s, p, m: progress("keyframes", 0.05 + 0.25 * p, m),
                should_stop=should_stop)
            if expr is None:
                return None
            track["expr"] = expr
            if key and track["expr"]:
                cache[key] = track["expr"]
                job.save("expr_cache.json", cache, compact=True)
        if should_stop and should_stop():
            return None
        job.save("track.json", track, compact=True)
    if should_stop and should_stop():
        return None
    kfs = keyframes.select_keyframes(faces, track, transcript, cfg)
    kfs = keyframes.pack_context(job.video, job.dir, kfs, track, transcript, faces, cfg, progress, should_stop=should_stop)
    if kfs is None or (should_stop and should_stop()):
        return None
    keyframes.save_keyframes(job.dir, kfs)
    keyframes.write_filmstrip(job.dir, kfs)
    return kfs


def stage_b(job, faces, track, transcript, kfs, cfg, progress=_noop, mock=False, should_stop=None):
    analyzer = MockAnalyzer(cfg, job_dir=job.dir, should_stop=should_stop) if mock else Analyzer(cfg, job_dir=job.dir, should_stop=should_stop)
    for kf in kfs:
        kf["_box"] = (keyframes.sample_track(track, kf["t"]) or (None, 0))[0]
    calibrated = 0
    if not mock and hasattr(analyzer, "is_omni") and analyzer.is_omni():
        results = analyzer.run_omni_keyframes(job.video, kfs, faces, progress)
        global_info = analyzer.run_omni_global(faces, kfs, results, transcript, progress)
        job.save("global.json", global_info)
    else:
        global_info = analyzer.run_global(faces, transcript, progress)
        job.save("global.json", global_info)
        results = analyzer.run_keyframes(kfs, global_info, progress)
        if hasattr(analyzer, "calibrate_keyframes"):
            calibrated = analyzer.calibrate_keyframes(kfs, results, global_info, progress)
    job.save("raw_keyframes.json", results)
    if analyzer.errors:
        job.save("llm_errors.json", analyzer.errors)
    usage = getattr(analyzer.client, "usage_log", None)
    if usage is not None:
        job.save("usage.json", usage)
    ok_count = sum(1 for r in results if r and r.get("scores"))
    if not mock and kfs and ok_count == 0:
        model = cfg["llm"].get("model", "")
        detail = analyzer.error_summary() or "大模型未返回有效情绪标注"
        raise LLMError(f"大模型调用命中 0/{len(kfs)} 帧（模型：{model}）：{detail}{_model_hint(model)}")
    meta = {"model": cfg["llm"].get("model", ""), "vision": analyzer.vision_label,
            "errors": analyzer.error_summary(), "calibrated": calibrated}
    rt_asr = getattr(analyzer, "omni_asr", None)
    if rt_asr:
        meta["realtime_asr"] = rt_asr
    emotion = emotion_builder.build(kfs, results, global_info, faces, cfg, meta=meta)
    job.save("emotion_data.json", emotion)
    low = emotion["meta"]["low_confidence"]
    why = f"（{analyzer.error_summary()}）" if analyzer.errors else ""
    progress("llm", 1.0, f"情绪标注完成：{len(emotion['keyframes'])} 个关键帧" + (f"，{low} 个为推断{why}" if low else ""))
    return emotion


def usage_summary(job):
    usage = job.load("usage.json", []) or []
    return {
        "calls": len(usage),
        "prompt_tokens": sum(int(u.get("prompt_tokens") or 0) for u in usage),
        "completion_tokens": sum(int(u.get("completion_tokens") or 0) for u in usage),
        "seconds": round(sum(float(u.get("seconds") or 0) for u in usage), 1),
    }


# -------------------------------------------------------------------------- finish
def finish(job, cfg, emotion=None, track=None, progress=_noop):
    from studio import render  # lazy: keeps stage A import-light

    emotion = emotion or job.load("emotion_data.json")
    track = track or job.load("track.json")
    out_dir = job.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    video_name = job.video.name
    if cfg["output"].get("copy_video", True):
        dst = out_dir / video_name
        if not dst.exists() or dst.stat().st_size != job.video.stat().st_size:
            progress("render", 0.3, "复制视频到输出目录…")
            shutil.copyfile(job.video, dst)
    html = render.build_html(job.dir, out_dir, video_name=video_name, emotion=emotion, track=track)
    progress("render", 1.0, f"已生成 {html}")
    return html


def open_path(path):
    path = Path(path)
    try:
        if sys.platform == "win32":
            os_start = subprocess.Popen(["cmd", "/c", "start", "", str(path)], shell=False)
            os_start.wait(timeout=5)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except OSError:
        webbrowser.open(path.as_uri())
