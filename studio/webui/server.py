"""Local web UI server: static page + JSON API + SSE progress. Standard library only.

Flow: POST /api/analyze (raw video body) -> stage A in a thread -> the page shows
the subject box-selection panel -> POST /api/jobs/<id>/select (box or person) ->
POST /api/jobs/<id>/generate -> result served from /output/<id>/.
"""
from __future__ import annotations

import json
import mimetypes
import queue
import re
import shutil
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from studio import assets, config, pipeline
from studio.llm.client import CancelledError, Client, LLMError

MIME = {
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime", ".mkv": "video/x-matroska",
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp",
    ".json": "application/json", ".html": "text/html; charset=utf-8", ".txt": "text/plain; charset=utf-8",
    ".js": "text/javascript", ".css": "text/css", ".onnx": "application/octet-stream",
}
VIDEO_EXT = {".mp4", ".m4v", ".webm", ".mov", ".mkv", ".avi", ".flv", ".ts", ".m2ts"}
SAFE_ID = re.compile(r"^[\w\-一-龥]{1,80}$")

_lock = threading.Lock()
_jobs = {}          # job_id -> _JobRun
_listeners = []     # SSE queues


_STAGE_WEIGHTS = {
    "faces": 0.20, "asr": 0.20, "select": 0.05, "keyframes": 0.15, "llm": 0.35, "render": 0.05,
}


def _calc_overall(progress, status):
    if status == "done":
        return 100
    total = 0.0
    for st, w in _STAGE_WEIGHTS.items():
        pr = progress.get(st)
        if pr:
            total += w * max(0.0, min(1.0, float(pr.get("frac") or 0.0)))
    return int(round(min(100.0, total * 100.0)))


def _dir_size(path):
    try:
        p = Path(path)
        if not p.is_dir():
            return 0
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    except OSError:
        return 0


def _read_job_display_meta(job_dir):
    ed_p = Path(job_dir) / "emotion_data.json"
    title, model = "", ""
    if ed_p.is_file():
        try:
            ed = json.loads(ed_p.read_text(encoding="utf-8"))
            title = str(ed.get("title") or "")[:60]
            model = str((ed.get("meta") or {}).get("model") or "")[:40]
        except Exception:  # noqa: BLE001
            pass
    try:
        updated = ed_p.stat().st_mtime if ed_p.is_file() else Path(job_dir).stat().st_mtime
    except OSError:
        updated = time.time()
    return title, model, updated


def _orphan_input_files():
    """Return video files in input/ that are not referenced by any on-disk job or active run."""
    refs = set()
    if config.JOBS_DIR.is_dir():
        for d in config.JOBS_DIR.iterdir():
            fp = d / "faces.json"
            if d.is_dir() and fp.is_file():
                try:
                    name = json.loads(fp.read_text(encoding="utf-8")).get("video")
                    if name:
                        refs.add(str(name))
                except Exception:  # noqa: BLE001
                    pass
    with _lock:
        for run in _jobs.values():
            if run.job and run.job.video:
                refs.add(run.job.video.name)
    out = []
    if config.INPUT_DIR.is_dir():
        for f in sorted(config.INPUT_DIR.iterdir()):
            if f.is_file() and f.suffix.lower() in VIDEO_EXT and f.name not in refs:
                try:
                    sz = f.stat().st_size
                except OSError:
                    sz = 0
                out.append((f, sz))
    return out


def _safe_rmtree(root, target_name):
    if not SAFE_ID.match(target_name):
        return 0
    base = Path(root).resolve()
    target = (base / target_name).resolve()
    if not target.exists() or target == base:
        return 0
    try:
        target.relative_to(base)
    except ValueError:
        return 0
    freed = _dir_size(target)
    shutil.rmtree(target, ignore_errors=True)
    return freed


class _JobRun:
    def __init__(self, job, cfg):
        self.job = job
        self.cfg = cfg
        self.status = "analyzing"   # analyzing | awaiting_selection | planning | awaiting_confirm | generating | done | cancelled | error
        self.progress = {}
        self.logs = []
        self.overall = 0
        self.started_at = time.time()
        self.error = None
        self.faces = None
        self.asr = None
        self.track = None
        self.keyframes = None
        self.selection = []
        self.selection_b = []
        self.result = None
        self.usage = None
        self.created = time.time()
        self.cancel_event = threading.Event()
        self._plan_seq = 0
        self._gen_seq = 0
        self._plan_lock = threading.Lock()

    # -- helpers ---------------------------------------------------------------
    def _push_log(self, stage, message):
        if not message:
            return None
        ts = time.strftime("%H:%M:%S")
        entry = {"ts": ts, "stage": stage, "message": str(message)}
        # Deduplicate noisy identical back-to-back messages
        if self.logs and self.logs[-1]["message"] == entry["message"] and self.logs[-1]["stage"] == stage:
            self.logs[-1]["ts"] = ts
            return self.logs[-1]
        self.logs.append(entry)
        if len(self.logs) > 80:
            self.logs = self.logs[-80:]
        return entry

    def report(self, stage, frac, message):
        with _lock:
            self.progress[stage] = {"frac": round(float(frac), 3), "message": message}
            self.overall = _calc_overall(self.progress, self.status)
            entry = self._push_log(stage, message)
            overall = self.overall
            elapsed = round(time.time() - (self.started_at or self.created), 1)
        _emit("progress", {
            "job": self.job.id, "stage": stage, "frac": round(float(frac), 3),
            "message": message, "status": self.status, "overall": overall,
            "elapsed": elapsed, "log": entry,
        })

    def set_status(self, status, error=None, note=None):
        with _lock:
            self.status = status
            self.error = error
            if status in ("analyzing", "planning", "generating") and not error:
                self.started_at = time.time()
            self.overall = _calc_overall(self.progress, self.status)
            msg = note or error
            entry = self._push_log("status", msg) if msg else None
            overall = self.overall
            started_at = self.started_at
        _emit("status", {
            "job": self.job.id, "status": status, "error": error,
            "overall": overall, "started_at": started_at, "log": entry,
        })

    def persons(self):
        return (self.faces or {}).get("persons") or []

    def summary(self):
        jdir = self.job.dir
        odir = self.job.output_dir
        title, model, updated_at = _read_job_display_meta(jdir)
        jobs_bytes = _dir_size(jdir)
        output_bytes = _dir_size(odir)
        return {
            "id": self.job.id, "status": self.status, "error": self.error, "progress": dict(self.progress),
            "overall": self.overall, "started_at": self.started_at,
            "created": self.created, "updated_at": round(updated_at, 1),
            "video_name": self.job.video.name,
            "title": title, "model": model,
            "jobs_bytes": jobs_bytes, "output_bytes": output_bytes,
            "size_bytes": jobs_bytes + output_bytes,
            "has_output": (odir / "index.html").is_file(),
        }

    def full(self):
        f = self.faces or {}
        a = self.asr or {}
        persons = self.persons()
        meta_errors, meta_low = "", 0
        ed_p = self.job.path("emotion_data.json")
        if ed_p.is_file():
            try:
                emeta = (json.loads(ed_p.read_text(encoding="utf-8")) or {}).get("meta") or {}
                meta_errors = str(emeta.get("errors") or "")
                meta_low = int(emeta.get("low_confidence") or 0)
            except Exception:  # noqa: BLE001
                pass
        return {
            **self.summary(),
            "meta_errors": meta_errors, "meta_low_confidence": meta_low,
            "logs": list(self.logs),
            "video": {"name": self.job.video.name, "width": f.get("width"), "height": f.get("height"),
                      "duration": f.get("duration"), "url": f"/video/{self.job.id}"},
            "faces": {k: f.get(k) for k in ("cuts", "freeze_runs", "outro_start", "shots", "reid")} if f else None,
            "persons": [{**p, "thumb": f"/jobs/{self.job.id}/persons/p{p['id']}.jpg",
                         "thumbs": [f"/jobs/{self.job.id}/{t}" for t in p.get("thumbs", [])]} for p in persons],
            "asr": {"provider": a.get("provider"), "model": a.get("model"), "text": a.get("text", ""),
                    "segments": a.get("segments", []), "error": a.get("error")} if a else None,
            "selection": list(self.selection),
            "selection_b": list(self.selection_b),
            "selected_persons": [p["id"] for p in persons if set(p["tracks"]) <= set(self.selection)],
            "selected_persons_b": [p["id"] for p in persons if set(p["tracks"]) <= set(self.selection_b) and self.selection_b],
            "selected_shots": sorted({t["shot"] for t in f.get("tracks", []) if t["id"] in set(self.selection)}),
            "selected_shots_b": sorted({t["shot"] for t in f.get("tracks", []) if t["id"] in set(self.selection_b)}),
            "track_frames": sum(1 for s in self.track["samples"] if s[1]) if self.track else 0,
            "keyframes": ([{"idx": k["idx"], "t": k["t"], "why": k["why"], "thumb": f"/jobs/{self.job.id}/{k['thumb']}" if k.get("thumb") else None}
                          for k in self.keyframes] if self.keyframes else None),
            "filmstrip": f"/jobs/{self.job.id}/filmstrip.jpg" if (self.job.path("filmstrip.jpg")).exists() else None,
            "result": self.result, "usage": self.usage,
        }


def _emit(event, data):
    with _lock:
        targets = list(_listeners)
    for q in targets:
        try:
            q.put_nowait((event, data))
        except queue.Full:
            pass


# ------------------------------------------------------------------ background work
def _needs_selection(faces):
    major = [p for p in faces.get("persons") or [] if not p.get("minor")]
    return len(major) >= 2


def _run_stage_a(run):
    """Faces first (selection panel appears right away), then the transcript; plan once both exist."""
    def on_faces(faces):
        run.faces = faces
        if _needs_selection(faces):
            run.set_status("awaiting_selection")
        else:
            run.selection = pipeline.auto_selection(faces)
            run.report("select", 0.5, "只有一位人物，已自动选中")

    try:
        run.cancel_event.clear()
        run.set_status("analyzing", note="开始本地分析…")
        a = pipeline.stage_a(run.job, run.cfg, progress=run.report, on_faces=on_faces,
                             should_stop=run.cancel_event.is_set)
        if run.cancel_event.is_set():
            run.set_status("cancelled", note="已停止分析")
            return
        run.faces, run.asr = a["faces"], a["asr"]
        if not run.selection and _needs_selection(run.faces):
            run.set_status("awaiting_selection", note="检测到多个人物，请选择要分析的人物")
        elif run.selection:
            run._plan_seq += 1
            _run_plan(run, "awaiting_confirm", run._plan_seq)
        else:
            run.selection = pipeline.auto_selection(run.faces)
            run._plan_seq += 1
            _run_plan(run, "awaiting_confirm", run._plan_seq)
    except CancelledError:
        run.set_status("cancelled", note="已停止分析")
    except Exception as exc:  # noqa: BLE001
        if run.cancel_event.is_set():
            run.set_status("cancelled", note="已停止分析")
            return
        traceback.print_exc()
        run.set_status("error", f"{type(exc).__name__}: {exc}")


def _run_plan(run, next_status, seq=None):
    """Subject track + keyframes. Serialised per-run; superseded runs exit early."""
    if run.asr is None or not run.selection:
        return
    if seq is None:
        seq = run._plan_seq
    stop_fn = lambda: seq != run._plan_seq or run.cancel_event.is_set()
    with run._plan_lock:
        if stop_fn():
            return
        try:
            sel = list(run.selection)
            sel_b = list(run.selection_b)
            run.set_status("planning", note="正在生成双主角轨迹与关键帧…" if sel_b else "正在生成主角轨迹与关键帧…")
            run.report("select", 0.8, "生成双主角轨迹…" if sel_b else "生成主角轨迹…")
            track = pipeline.apply_selection(run.job, run.faces, sel, run.cfg, progress=run.report,
                                             track_ids_b=sel_b if sel_b else None)
            if stop_fn():
                if run.cancel_event.is_set() and seq == run._plan_seq:
                    run.set_status("awaiting_selection", note="已停止规划")
                return
            run.track = track
            run.report("keyframes", 0.1, "规划关键帧…")
            kfs = pipeline.plan_keyframes(
                run.job, run.faces, track, run.asr, run.cfg,
                progress=run.report, should_stop=stop_fn)
            if stop_fn() or kfs is None:
                if run.cancel_event.is_set() and seq == run._plan_seq:
                    run.set_status("awaiting_selection", note="已停止规划")
                return
            run.keyframes = kfs
            run.set_status(next_status, note=f"规划完成，共 {len(kfs)} 个关键帧，等待确认生成")
        except CancelledError:
            if seq == run._plan_seq:
                run.set_status("awaiting_selection", note="已停止规划")
        except Exception as exc:  # noqa: BLE001
            if seq == run._plan_seq and not run.cancel_event.is_set():
                traceback.print_exc()
                run.set_status("error", f"{type(exc).__name__}: {exc}")


def _run_generate(run, mock, gen_seq):
    stop_fn = lambda: gen_seq != run._gen_seq or run.cancel_event.is_set()
    try:
        run.set_status("generating", note="开始调用大模型标注…" if not mock else "开始模拟试跑…")
        run.report("llm", 0.0, "准备调用…" if not mock else "模拟模式")
        if run.keyframes is None:
            _prepare(run)
        if stop_fn():
            if gen_seq == run._gen_seq:
                run.set_status("awaiting_confirm", note="已停止生成")
            return
        emotion = pipeline.stage_b(run.job, run.faces, run.track, run.asr, run.keyframes, run.cfg,
                                   progress=run.report, mock=mock, should_stop=stop_fn)
        if stop_fn():
            if gen_seq == run._gen_seq:
                run.set_status("awaiting_confirm", note="已停止生成")
            return
        run.report("render", 0.1, "渲染观察台…")
        html = pipeline.finish(run.job, run.cfg, emotion=emotion, track=run.track, progress=run.report)
        run.usage = pipeline.usage_summary(run.job)
        run.result = {"html": f"/output/{run.job.id}/index.html", "path": str(html), "dir": str(html.parent)}
        run.set_status("done", note=f"制作完成：{html.name}")
    except CancelledError:
        if gen_seq == run._gen_seq:
            run.set_status("awaiting_confirm", note="已停止生成，可调整参数或更换模型后重试")
    except LLMError as exc:
        if gen_seq == run._gen_seq:
            run.set_status("awaiting_confirm", f"大模型调用失败：{exc}")
    except Exception as exc:  # noqa: BLE001
        if gen_seq == run._gen_seq and not run.cancel_event.is_set():
            traceback.print_exc()
            run.set_status("error", f"{type(exc).__name__}: {exc}")


def _prepare(run):
    run.track = run.track or pipeline.apply_selection(run.job, run.faces, run.selection, run.cfg)
    run.keyframes = run.keyframes or pipeline.plan_keyframes(run.job, run.faces, run.track, run.asr, run.cfg)


def _spawn(fn, *args):
    t = threading.Thread(target=fn, args=args, daemon=True)
    t.start()
    return t


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "emotion-studio/0.1"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    # -- helpers ---------------------------------------------------------------
    def _json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def _file(self, path, download_name=None):
        path = Path(path)
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        size = path.stat().st_size
        ctype = MIME.get(path.suffix.lower()) or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        status = HTTPStatus.OK
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else size - 1
                elif m.group(2):
                    start = max(0, size - int(m.group(2)))
                end = min(end, size - 1)
                status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(max(0, end - start + 1)))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename*=UTF-8\'\'{download_name}')
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _job(self, job_id):
        run = _jobs.get(job_id)
        if run is None and SAFE_ID.match(job_id) and (config.JOBS_DIR / job_id / "faces.json").exists():
            video = _video_for(job_id)
            if video:
                run = _JobRun(pipeline.Job(video, job_id=job_id), self.server.cfg)
                run.faces = run.job.load("faces.json")
                run.asr = run.job.load("asr.json")
                run.track = run.job.load("track.json")
                sel_saved = run.job.load("selection.json")
                if isinstance(sel_saved, dict):
                    run.selection = [int(t) for t in (sel_saved.get("a") or [])]
                    run.selection_b = [int(t) for t in (sel_saved.get("b") or [])]
                elif run.track and isinstance(run.track.get("subjects"), list) and len(run.track["subjects"]) >= 2:
                    run.selection = [int(t) for t in (run.track["subjects"][0].get("tracks") or [])]
                    run.selection_b = [int(t) for t in (run.track["subjects"][1].get("tracks") or [])]
                run.keyframes = run.job.load("keyframes.json")
                run.usage = pipeline.usage_summary(run.job) if run.job.path("usage.json").exists() else None
                if run.faces:
                    run.progress["faces"] = {"frac": 1.0, "message": f"检测到 {len(run.faces.get('tracks') or [])} 条轨迹，{len(run.faces.get('persons') or [])} 个人物"}
                if run.asr:
                    run.progress["asr"] = {"frac": 1.0, "message": f"转写 {len(run.asr.get('segments') or [])} 句"}
                if run.track:
                    run.progress["select"] = {"frac": 1.0, "message": "已选定分析人物"}
                if run.keyframes:
                    run.progress["keyframes"] = {"frac": 1.0, "message": f"关键帧 {len(run.keyframes)} 个已就绪"}
                run.overall = _calc_overall(run.progress, run.status)
                _jobs[job_id] = run
                if (run.job.output_dir / "index.html").exists():
                    run.result = {"html": f"/output/{job_id}/index.html", "path": str(run.job.output_dir / "index.html"), "dir": str(run.job.output_dir)}
                    run.progress["llm"] = {"frac": 1.0, "message": "已完成"}
                    run.progress["render"] = {"frac": 1.0, "message": "已生成"}
                    run.status = "done"
                elif run.keyframes and run.track:
                    if not run.selection and run.faces:
                        run.selection = pipeline.auto_selection(run.faces)
                    run.status = "awaiting_confirm"
                elif run.faces and run.asr:
                    if not _needs_selection(run.faces):
                        run.selection = pipeline.auto_selection(run.faces)
                        run.status = "awaiting_selection" if not run.selection else "awaiting_confirm"
                    else:
                        run.status = "awaiting_selection"
                elif run.faces:
                    run.status = "awaiting_selection"
                else:
                    run.status = "error"
                    run.error = "上次分析未完成，请重新上传"
                run.overall = _calc_overall(run.progress, run.status)
        return run

    # -- routing ---------------------------------------------------------------
    def do_GET(self):
        url = urlparse(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        try:
            if not parts:
                return self._file(Path(__file__).with_name("index.html"))
            if parts == ["compare"]:
                return self._file(Path(__file__).with_name("compare.html"))
            if parts[0] == "api":
                return self._get_api(parts[1:], parse_qs(url.query))
            if parts[0] == "video" and len(parts) == 2:
                run = self._job(parts[1])
                return self._file(run.job.video) if run else self.send_error(HTTPStatus.NOT_FOUND)
            if parts[0] == "jobs" and len(parts) >= 3:
                run = self._job(parts[1])
                target = (run.job.dir / "/".join(parts[2:])).resolve() if run else None
                if run and target and str(target).startswith(str(run.job.dir.resolve())) and target.is_file():
                    return self._file(target)
                return self.send_error(HTTPStatus.NOT_FOUND)
            if parts[0] == "output" and len(parts) >= 2:
                base = (config.OUTPUT_DIR / parts[1]).resolve()
                target = (base / "/".join(parts[2:]) if len(parts) > 2 else base / "index.html").resolve()
                if str(target).startswith(str(base)) and target.is_file():
                    return self._file(target)
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self.send_error(HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            try:
                self._json({"ok": False, "error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
            except Exception:  # noqa: BLE001
                pass

    def do_POST(self):
        url = urlparse(self.path)
        parts = [unquote(p) for p in url.path.split("/") if p]
        try:
            if parts[:1] != ["api"]:
                return self.send_error(HTTPStatus.NOT_FOUND)
            return self._post_api(parts[1:])
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            try:
                self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.INTERNAL_SERVER_ERROR)
            except Exception:  # noqa: BLE001
                pass

    # -- GET api ---------------------------------------------------------------
    def _get_api(self, parts, q):
        if parts == ["state"]:
            cfg = self.server.cfg
            # Jobs from earlier runs live on disk; surface them so the history survives a restart.
            if config.JOBS_DIR.is_dir():
                for d in sorted(config.JOBS_DIR.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)[:200]:
                    if d.is_dir() and (d / "faces.json").exists() and d.name not in _jobs:
                        self._job(d.name)
            models = {
                "yunet": assets.model_path(assets.YUNET).exists(),
                "sface": assets.model_path(assets.SFACE).exists(),
                "ferplus": assets.model_path(assets.FERPLUS).exists(),
                "whisper": {m: (config.MODELS_DIR / "whisper" / f"models--Systran--faster-whisper-{m}").exists() for m in ("small", "medium", "large-v3")},
            }
            with _lock:
                jobs = [r.summary() for r in _jobs.values()]
            jobs.sort(key=lambda x: -(x.get("updated_at") or x.get("created") or 0))
            orphans = _orphan_input_files()
            paths = {
                "jobs": str(config.JOBS_DIR.resolve()),
                "output": str(config.OUTPUT_DIR.resolve()),
                "input": str(config.INPUT_DIR.resolve()),
                "jobs_bytes": _dir_size(config.JOBS_DIR),
                "output_bytes": _dir_size(config.OUTPUT_DIR),
                "input_bytes": _dir_size(config.INPUT_DIR),
                "orphan_input_count": len(orphans),
                "orphan_input_bytes": sum(sz for _, sz in orphans),
            }
            return self._json({"config": config.redact(cfg), "presets": config.PRESETS, "density_presets": config.DENSITY_PRESETS,
                               "has_key": config.has_key(cfg), "models": models, "jobs": jobs, "paths": paths, "chrome": True})
        if parts == ["compare"]:
            a_id = (q.get("a") or [""])[0]
            b_id = (q.get("b") or [""])[0]
            if not SAFE_ID.match(a_id) or not SAFE_ID.match(b_id):
                return self._json({"ok": False, "error": "参数无效"}, HTTPStatus.BAD_REQUEST)
            pa = config.JOBS_DIR / a_id / "emotion_data.json"
            pb = config.JOBS_DIR / b_id / "emotion_data.json"
            if not pa.is_file() or not pb.is_file():
                return self._json({"ok": False, "error": "找不到对应的 emotion_data.json"}, HTTPStatus.NOT_FOUND)
            from studio.eval import compare as eval_compare
            emo_a = json.loads(pa.read_text(encoding="utf-8"))
            emo_b = json.loads(pb.read_text(encoding="utf-8"))
            def _u(jid):
                up = config.JOBS_DIR / jid / "usage.json"
                if not up.is_file():
                    return None
                raw = json.loads(up.read_text(encoding="utf-8")) or []
                return {
                    "calls": len(raw),
                    "prompt_tokens": sum(int(x.get("prompt_tokens") or 0) for x in raw),
                    "completion_tokens": sum(int(x.get("completion_tokens") or 0) for x in raw),
                    "seconds": round(sum(float(x.get("seconds") or 0) for x in raw), 1),
                }
            return self._json({
                "ok": True,
                "a": {"id": a_id, "emotion": emo_a, "usage": _u(a_id)},
                "b": {"id": b_id, "emotion": emo_b, "usage": _u(b_id)},
                "metrics": eval_compare(emo_b, emo_a),
            })
        if parts == ["events"]:
            return self._sse()
        if len(parts) == 2 and parts[0] == "jobs":
            run = self._job(parts[1])
            return self._json(run.full() if run else {"error": "not found"}, HTTPStatus.OK if run else HTTPStatus.NOT_FOUND)
        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "detections":
            run = self._job(parts[1])
            faces = (run.faces if run else None) or {}
            return self._json({"detections": faces.get("detections", []), "tracks": {str(t["id"]): {"shot": t["shot"], "n": t["n"], "first_t": t["first_t"], "last_t": t["last_t"]} for t in faces.get("tracks", [])}})
        return self._json({"error": "unknown"}, HTTPStatus.NOT_FOUND)

    # -- POST api --------------------------------------------------------------
    def _post_api(self, parts):
        if parts == ["config"]:
            body = self._body_json()
            cfg = self.server.cfg
            patch = {}
            for dotted in ("llm.base_url", "llm.model", "llm.protocol", "llm.temperature", "llm.concurrency", "llm.images", "llm.audio_mode", "llm.calibrate",
                           "asr.provider", "asr.model", "asr.language",
                           "keyframes.budget", "keyframes.per_seconds", "keyframes.max_gap", "keyframes.min_gap",
                           "output.copy_video"):
                section, key = dotted.split(".")
                if section in body and key in body[section]:
                    cfg[section][key] = body[section][key]
                    patch[dotted] = body[section][key]
            # The key is held in memory for this session; it only hits the disk when asked to.
            if "llm" in body and body["llm"].get("api_key"):
                cfg["llm"]["api_key"] = str(body["llm"]["api_key"]).strip()
            if body.get("clear_key"):
                cfg["llm"]["api_key"] = ""
                config.save_local({"llm.api_key": ""})
            if body.get("save") and patch:
                config.save_local(patch)
            if body.get("save_key") and cfg["llm"].get("api_key"):
                config.save_local({"llm.api_key": cfg["llm"]["api_key"]})
            self.server.cfg = cfg
            return self._json({"ok": True, "config": config.redact(cfg), "has_key": config.has_key(cfg)})
        if parts == ["history", "open_dir"]:
            target = str(self._body_json().get("target") or "jobs")
            mapping = {"jobs": config.JOBS_DIR, "output": config.OUTPUT_DIR, "input": config.INPUT_DIR}
            folder = mapping.get(target)
            if not folder:
                return self._json({"ok": False, "error": "未知目录"}, HTTPStatus.BAD_REQUEST)
            folder.mkdir(parents=True, exist_ok=True)
            pipeline.open_path(folder)
            return self._json({"ok": True, "path": str(folder.resolve())})
        if parts == ["history", "cleanup"]:
            body = self._body_json()
            mode = str(body.get("mode") or "unfinished")
            include_output = bool(body.get("include_output"))
            req_ids = set(body.get("ids") or [])
            # Ensure on-disk history is loaded first.
            if config.JOBS_DIR.is_dir():
                for d in config.JOBS_DIR.iterdir():
                    if d.is_dir() and (d / "faces.json").exists() and d.name not in _jobs:
                        self._job(d.name)
            deleted, freed = [], 0
            with _lock:
                candidates = list(_jobs.items())
            for jid, run in candidates:
                if run.status in ("analyzing", "planning", "generating"):
                    continue
                hit = False
                if mode == "ids":
                    hit = jid in req_ids
                elif mode == "all":
                    hit = True
                elif mode == "unfinished":
                    hit = run.status != "done"
                if not hit:
                    continue
                run.cancel_event.set()
                run._plan_seq += 1
                run._gen_seq += 1
                with _lock:
                    _jobs.pop(jid, None)
                freed += _safe_rmtree(config.JOBS_DIR, jid)
                if include_output:
                    freed += _safe_rmtree(config.OUTPUT_DIR, jid)
                deleted.append(jid)
                _emit("cleared", {"job": jid})
            return self._json({"ok": True, "deleted": deleted, "freed_bytes": freed})
        if parts == ["history", "cleanup_orphans"]:
            base = config.INPUT_DIR.resolve()
            deleted, freed = [], 0
            for f, sz in _orphan_input_files():
                target = f.resolve()
                try:
                    target.relative_to(base)
                except ValueError:
                    continue
                try:
                    target.unlink()
                    deleted.append(target.name)
                    freed += sz
                except OSError:
                    pass
            return self._json({"ok": True, "deleted": deleted, "freed_bytes": freed})
        if parts == ["test"]:
            try:
                return self._json({"ok": True, **Client(self.server.cfg).test()})
            except LLMError as exc:
                return self._json({"ok": False, "error": str(exc)})
        if parts == ["analyze"]:
            name = unquote(self.headers.get("X-Filename") or "video.mp4")
            name = pipeline.safe_stem(name) + Path(name).suffix.lower()
            if Path(name).suffix not in VIDEO_EXT:
                return self._json({"ok": False, "error": f"不支持的文件类型：{Path(name).suffix}"}, HTTPStatus.BAD_REQUEST)
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0:
                return self._json({"ok": False, "error": "空文件"}, HTTPStatus.BAD_REQUEST)
            config.INPUT_DIR.mkdir(parents=True, exist_ok=True)
            tmp = config.INPUT_DIR / f".upload_{int(time.time() * 1000)}{Path(name).suffix}"
            remaining = n
            with open(tmp, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
            # Same name + same size = the same file is already there: reuse instead of overwriting.
            size = tmp.stat().st_size
            dest = config.INPUT_DIR / name
            k = 1
            while dest.exists():
                if dest.stat().st_size == size:
                    tmp.unlink(missing_ok=True)
                    break
                dest = config.INPUT_DIR / f"{pipeline.safe_stem(name)}_{k}{Path(name).suffix}"
                k += 1
            else:
                tmp.replace(dest)
            job = pipeline.Job(dest)
            run = _JobRun(job, self.server.cfg)
            _jobs[job.id] = run
            _spawn(_run_stage_a, run)
            return self._json({"ok": True, "job": job.id})
        if len(parts) >= 3 and parts[0] == "jobs":
            run = self._job(parts[1])
            if not run:
                return self._json({"ok": False, "error": "job not found"}, HTTPStatus.NOT_FOUND)
            action = parts[2]
            if action == "select":
                return self._select(run, self._body_json())
            if action == "transcript":
                return self._transcript(run, self._body_json())
            if action == "generate":
                body = self._body_json()
                if body.get("budget"):
                    run.cfg["keyframes"]["budget"] = int(body["budget"])
                if not run.selection:
                    return self._json({"ok": False, "error": "请先选择分析人物"})
                if run.status in ("generating", "planning", "analyzing"):
                    return self._json({"ok": False, "error": "当前正在处理中"})
                run.cancel_event.clear()
                run._gen_seq += 1
                _spawn(_run_generate, run, bool(body.get("mock")), run._gen_seq)
                return self._json({"ok": True})
            if action == "cancel":
                run.cancel_event.set()
                run._plan_seq += 1
                run.report("llm" if run.status == "generating" else ("keyframes" if run.status == "planning" else "faces"),
                           (run.progress.get("llm") or {}).get("frac", 0.0) if run.status == "generating" else 0.0,
                           "收到停止指令，正在中断当前任务…")
                return self._json({"ok": True, "status": run.status})
            if action == "clear":
                run.cancel_event.set()
                run._plan_seq += 1
                run._gen_seq += 1
                jid = run.job.id
                with _lock:
                    _jobs.pop(jid, None)
                freed = _safe_rmtree(config.JOBS_DIR, jid)
                _emit("cleared", {"job": jid})
                return self._json({"ok": True, "cleared": jid, "freed_bytes": freed})
            if action == "delete":
                if run.status in ("analyzing", "planning", "generating"):
                    return self._json({"ok": False, "error": "任务正在运行中，请先停止再删除"}, HTTPStatus.CONFLICT)
                body = self._body_json()
                include_output = bool(body.get("include_output"))
                run.cancel_event.set()
                run._plan_seq += 1
                run._gen_seq += 1
                jid = run.job.id
                with _lock:
                    _jobs.pop(jid, None)
                freed = _safe_rmtree(config.JOBS_DIR, jid)
                if include_output:
                    freed += _safe_rmtree(config.OUTPUT_DIR, jid)
                _emit("cleared", {"job": jid})
                return self._json({"ok": True, "deleted": jid, "freed_bytes": freed})
            if action == "replan":
                if run.status in ("generating", "planning", "analyzing"):
                    return self._json({"ok": False, "error": "当前正在处理中"})
                run.cancel_event.clear()
                body = self._body_json()
                dp = config.DENSITY_PRESETS.get(str(body.get("density") or ""))
                if dp:
                    for k in ("budget", "per_seconds", "max_gap", "min_gap"):
                        run.cfg["keyframes"][k] = dp[k]
                for k in ("budget", "per_seconds", "max_gap", "min_gap"):
                    if body.get(k) is not None:
                        run.cfg["keyframes"][k] = int(body[k]) if k == "budget" else float(body[k])
                run.keyframes = None
                run._plan_seq += 1
                _spawn(_run_plan, run, "awaiting_confirm", run._plan_seq)
                return self._json({"ok": True})
            if action == "open":
                if run.result:
                    pipeline.open_path(run.result["path"])
                return self._json({"ok": bool(run.result)})
        return self._json({"error": "unknown"}, HTTPStatus.NOT_FOUND)

    def _select(self, run, body):
        if not run.faces:
            return self._json({"ok": False, "error": "人脸检测尚未完成"})
        slot = str(body.get("slot") or "A").upper()
        if slot not in ("A", "B"):
            slot = "A"
        resp = {"ok": True, "slot": slot}
        cur_sel = run.selection_b if slot == "B" else run.selection
        new_sel = None
        if body.get("person_id") is not None:
            new_sel = pipeline.selection_from_person(run.faces, body["person_id"])
            resp["person"] = int(body["person_id"])
        elif body.get("tracks") is not None:
            new_sel = [int(t) for t in body["tracks"] if any(tr["id"] == int(t) for tr in run.faces["tracks"])]
            if slot == "A" and not new_sel:
                run.selection_b = []
        elif body.get("rect") and body.get("t") is not None:
            m = pipeline.match_box(run.faces, float(body["t"]), [float(v) for v in body["rect"]])
            resp["match"] = m
            if m.get("matched"):
                tid = m["track"]
                person = pipeline.person_of_track(run.faces, tid)
                cluster = list(person["tracks"]) if person else [tid]
                shots_of = {tr["shot"] for tr in run.faces["tracks"] if tr["id"] in set(cluster)}
                sel_shots = {tr["shot"] for tr in run.faces["tracks"] if tr["id"] in set(cur_sel)}
                if shots_of <= sel_shots:
                    new_sel = sorted(cluster)
                else:
                    new_sel = sorted(set(cur_sel) | set(cluster))
                resp["person"] = person["id"] if person else None
        else:
            return self._json({"ok": False, "error": "缺少选择参数"})
        if new_sel is not None:
            other = set(run.selection if slot == "B" else run.selection_b)
            if slot == "B" and new_sel and other and set(new_sel) == other:
                return self._json({"ok": False, "error": "人物 B 不能与人物 A 相同，请另选他人"})
            if slot == "A" and new_sel and other and set(new_sel) == other:
                run.selection_b = []
            if slot == "B":
                run.selection_b = new_sel
            else:
                run.selection = new_sel
        run.job.save("selection.json", {"a": list(run.selection), "b": list(run.selection_b)})
        run._plan_seq += 1
        seq = run._plan_seq
        run.track, run.keyframes = None, None
        if not run.selection:
            run.set_status("awaiting_selection")
        elif run.asr is not None and run.status not in ("generating", "analyzing"):
            _spawn(_run_plan, run, "awaiting_confirm", seq)
        else:
            run.report("select", 0.5, "已选定人物，等待语音转写完成后继续…")
        resp.update({
            "selection": list(run.selection),
            "selection_b": list(run.selection_b),
            "selected_persons": [p["id"] for p in run.persons() if set(p["tracks"]) <= set(run.selection)],
            "selected_persons_b": [p["id"] for p in run.persons() if set(p["tracks"]) <= set(run.selection_b) and run.selection_b],
        })
        return self._json(resp)

    def _transcript(self, run, body):
        segs = []
        for line in str(body.get("text", "")).splitlines():
            m = re.match(r"\s*\[(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\]\s*(.+?)\s*$", line)
            if m:
                segs.append({"start": float(m.group(1)), "end": float(m.group(2)), "text": m.group(3), "words": []})
        if not segs and str(body.get("text", "")).strip():
            return self._json({"ok": False, "error": "没有识别到任何 [起-止] 文本 行"})
        segs.sort(key=lambda s: s["start"])
        run.asr = {**(run.asr or {}), "segments": segs, "text": " ".join(s["text"] for s in segs), "edited": True}
        run.job.save("asr.json", run.asr)
        run.keyframes = None
        if run.status not in ("generating", "analyzing"):
            run._plan_seq += 1
            _spawn(_run_plan, run, "awaiting_confirm", run._plan_seq)
        return self._json({"ok": True, "segments": len(segs)})

    # -- SSE -------------------------------------------------------------------
    def _sse(self):
        q = queue.Queue(maxsize=500)
        with _lock:
            _listeners.append(q)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(b"event: hello\ndata: {}\n\n")
            self.wfile.flush()
            while True:
                try:
                    event, data = q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            with _lock:
                if q in _listeners:
                    _listeners.remove(q)


def _video_for(job_id):
    """Re-attach to a previous job folder: find its video in input/ or the output copy."""
    d = config.JOBS_DIR / job_id
    faces = d / "faces.json"
    if not faces.exists():
        return None
    try:
        name = json.load(open(faces, encoding="utf-8")).get("video")
    except Exception:  # noqa: BLE001
        return None
    for cand in (config.INPUT_DIR / name, config.OUTPUT_DIR / job_id / name):
        if name and cand.exists():
            return cand
    return None


def serve(port=None, open_browser=None, host="127.0.0.1"):
    cfg = config.load()
    port = int(port or cfg["webui"].get("port", 8765))
    open_browser = cfg["webui"].get("open_browser", True) if open_browser is None else open_browser
    httpd = None
    for p in range(port, port + 12):
        try:
            httpd = ThreadingHTTPServer((host, p), Handler)
            port = p
            break
        except OSError:
            continue
    if httpd is None:
        raise RuntimeError(f"端口 {port}~{port + 11} 都被占用")
    httpd.cfg = cfg
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    print(f"情绪观察台已启动: {url}   (Ctrl+C 退出)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return url
