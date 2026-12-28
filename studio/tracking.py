"""Multi-face tracking, person clustering across shots and subject track building.

Stage A, detection pass (one decode of the video):
  * every frame is scanned for *all* faces (YuNet) and detections are linked
    into tracks by greedy centre-distance / IoU matching;
  * scene cuts and freeze runs come from the small-gray frame difference;
  * tracks are split at cuts afterwards, short tracks are dropped;
  * tracks are clustered into people with SFace embeddings (heuristic fallback);
  * the outro is the earliest cut after which no face is ever seen again.

After the user picks a person, `build_subject_track` turns the chosen tracks
into the same `track.json` the deck has always consumed (interpolation,
bidirectional EMA smoothing, 15 Hz downsample with padding).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from studio import assets, probe

MOTION_SIZE = 48
MIN_FACE_H = 0.04          # fraction of frame height; smaller faces are ignored
REID_MIN_FACE_H = 0.08     # faces smaller than this get unreliable embeddings -> never merged
# Cosine distance constant moved between OpenCV 4.x and 5.x.
_COSINE = getattr(cv2, "FaceRecognizerSF_FR_COSINE", getattr(cv2, "FaceRecognizerSF_DISTTYPE_COSINE", 1))


# --------------------------------------------------------------------------- utils
def _det_size(width, height):
    """Detection input size: longer side scaled to 640, aspect preserved."""
    scale = 640.0 / max(1, max(width, height))
    return max(32, int(round(width * scale))), max(32, int(round(height * scale)))


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _match_cost(det, last_box):
    size = 0.5 * (last_box[2] + det["w"])
    d = math.hypot(det["cx"] - last_box[0], det["cy"] - last_box[1]) / max(size, 0.02)
    iou = _iou(last_box, (det["cx"], det["cy"], det["w"], det["h"]))
    return d - 1.5 * iou, d, iou


def match_box(dets, rect):
    """Match a user-drawn rectangle to one of the detections of a frame.

    dets: [[cx, cy, w, h, score, yaw, track_id], ...] normalised; rect: [x, y, w, h]
    normalised. Returns (det or None, how) where how is "iou" | "inside" | None.
    """
    rx, ry, rw, rh = rect
    rbox = (rx + rw / 2, ry + rh / 2, rw, rh)
    best, best_iou = None, 0.0
    for d in dets:
        v = _iou(rbox, (d[0], d[1], d[2], d[3]))
        if v > best_iou:
            best, best_iou = d, v
    if best is not None and best_iou >= 0.1:
        return best, "iou"
    # The user framed the upper body: a face centre inside the rectangle counts.
    for d in dets:
        if rx <= d[0] <= rx + rw and ry <= d[1] <= ry + rh:
            return d, "inside"
    return None, None


def shot_index(t, cuts):
    return sum(1 for c in cuts if c <= t)


def shots_list(duration, cuts):
    bounds = [0.0] + list(cuts) + [float(duration)]
    return [{"start": round(bounds[i], 3), "end": round(bounds[i + 1], 3)} for i in range(len(bounds) - 1)]


# ------------------------------------------------------------------- cuts / freezes
def detect_cuts_freezes(diffs, duration, cuts_cfg):
    """Returns (cuts, freeze_runs, threshold). `diffs` is [(t, diff), ...]."""
    if not diffs:
        return [], [], 0.0
    vals = np.array([d for _, d in diffs], dtype=np.float64)
    cfg_thr = cuts_cfg.get("threshold")
    thr = float(cfg_thr) if cfg_thr else max(18.0, float(vals.mean()) + 6.0 * float(vals.std()))
    min_gap = float(cuts_cfg.get("min_gap", 0.4))

    cuts = []
    for i in range(2, len(diffs)):
        t, d = diffs[i]
        if d > thr and (not cuts or t - cuts[-1] >= min_gap):
            cuts.append(round(t, 3))

    freeze_diff = float(cuts_cfg.get("freeze_diff", 0.25))
    freeze_min = float(cuts_cfg.get("freeze_min", 0.4))
    raw = []
    start = None
    for t, d in diffs[3:]:
        if d < freeze_diff:
            if start is None:
                start = t
        elif start is not None:
            if t - start >= freeze_min:
                raw.append([start, t])
            start = None
    if start is not None and duration - start >= freeze_min:
        raw.append([start, float(duration)])
    # Merge runs split by a single jittery frame, but never across a cut.
    merged = []
    for run in raw:
        crosses_cut = bool(merged) and any(merged[-1][1] - 0.05 <= c <= run[0] + 0.05 for c in cuts)
        if merged and run[0] - merged[-1][1] < 0.12 and not crosses_cut:
            merged[-1][1] = run[1]
        else:
            merged.append(list(run))
    freeze_runs = [[round(a, 3), round(b, 3)] for a, b in merged]
    return cuts, freeze_runs, round(thr, 3)


def detect_outro(cuts, face_present, freeze_runs, duration):
    """Earliest cut after which faces are essentially never seen again."""
    times = np.array([t for t, _ in face_present], dtype=np.float64)
    present = np.array([bool(p) for _, p in face_present], dtype=bool)
    if len(times) == 0:
        return round(float(duration), 3)
    for c in cuts:
        after = present[times >= c]
        if len(after) and float(after.mean()) < 0.2 and duration - c >= 1.0:
            return round(float(c), 3)
    # No qualifying cut: a frozen tail without faces is an outro card too.
    if present.any():
        last_face = float(times[present][-1])
        tail = duration - last_face
        if tail >= 2.0 and any(a <= last_face + 0.5 and b >= duration - 0.2 for a, b in freeze_runs):
            return round(last_face + 0.05, 3)
    return round(float(duration), 3)


# ------------------------------------------------------------------------- tracking
class _Track:
    __slots__ = ("tid", "boxes", "last_box", "last_sample", "last_crop",
                 "best_q", "best_jpeg", "best_det")

    def __init__(self, tid, sample):
        self.tid = tid
        self.boxes = []            # [t, cx, cy, w, h, score, yaw, motion]
        self.last_box = None
        self.last_sample = sample
        self.last_crop = None
        self.best_q = -1.0
        self.best_jpeg = None
        self.best_det = None


def _motion_crop(gray_det, x, y, w, h):
    return cv2.getRectSubPix(gray_det, (MOTION_SIZE, MOTION_SIZE), (x + w / 2, y + h / 2))


def analyze_faces(video_path, job_dir, cfg, progress=None, should_stop=None):
    """Run the detection pass; write faces.json + person thumbnails; return the dict."""
    progress = progress or (lambda *a: None)
    job_dir = Path(job_dir)
    (job_dir / "persons").mkdir(parents=True, exist_ok=True)

    meta = probe.video_meta(video_path)
    W, H, fps, duration = meta["width"], meta["height"], meta["fps"], meta["duration"]
    step = 1 if duration <= 90 else 2
    n_samples = math.ceil(meta["n_frames"] / step)

    yunet = assets.ensure_model(assets.YUNET)
    det_w, det_h = _det_size(W, H)
    detector = cv2.FaceDetectorYN.create(str(yunet), "", (det_w, det_h),
                                         score_threshold=0.4, nms_threshold=0.3, top_k=50)
    sx, sy = 1.0 / det_w, 1.0 / det_h
    gap_samples = math.ceil(int(cfg["reid"]["max_gap_frames"]) / step)
    log_every = max(1, int(round(fps / 10.0 / step)))    # ~10 Hz detections for the UI

    cap = cv2.VideoCapture(str(video_path))
    prev_small = None
    diffs, face_present, det_log = [], [], []
    tracks = []
    idx = sample = 0
    best_frame_for_debug = None

    while True:
        if should_stop and should_stop():
            cap.release()
            from studio.llm.client import CancelledError
            raise CancelledError("已手动停止")
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step != 0:
            idx += 1
            continue
        t = idx / fps

        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff = 0.0 if prev_small is None else float(np.mean(np.abs(gray - prev_small)))
        diffs.append((t, diff))
        prev_small = gray

        det_img = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
        _, faces = detector.detect(det_img)
        dets = []
        if faces is not None and len(faces) > 0:
            gray_det = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
            for d in faces:
                x, y, w, h = float(d[0]), float(d[1]), float(d[2]), float(d[3])
                nw, nh = w * sx, h * sy
                if nh < MIN_FACE_H or nw < MIN_FACE_H * 0.5:
                    continue
                re_x, le_x, nose_x = float(d[4]) * sx, float(d[6]) * sx, float(d[8]) * sx
                eye_span = max(abs(le_x - re_x), 1e-4)
                dets.append({
                    "cx": (x + w * 0.5) * sx, "cy": (y + h * 0.5) * sy, "w": nw, "h": nh,
                    "score": float(d[-1]), "yaw": (nose_x - 0.5 * (re_x + le_x)) / eye_span,
                    "det14": [float(v) for v in d[:14]],
                    "crop": _motion_crop(gray_det, x, y, w, h),
                })

        active = [tr for tr in tracks if sample - tr.last_sample <= gap_samples]
        used = set()
        frame_log = []
        for det in sorted(dets, key=lambda d: -d["score"]):
            best, best_cost = None, 1e9
            for tr in active:
                if tr.tid in used:
                    continue
                cost, dcent, iou = _match_cost(det, tr.last_box)
                if (dcent < 1.6 or iou > 0.1) and cost < best_cost:
                    best, best_cost = tr, cost
            if best is None:
                best = _Track(len(tracks), sample)
                tracks.append(best)
                active.append(best)
                motion = 0.0
            else:
                motion = float(np.mean(np.abs(det["crop"] - best.last_crop))) / 255.0 if best.last_crop is not None else 0.0
            best.boxes.append([round(t, 4), det["cx"], det["cy"], det["w"], det["h"], det["score"], det["yaw"], motion])
            best.last_box = (det["cx"], det["cy"], det["w"], det["h"])
            best.last_sample = sample
            best.last_crop = det["crop"]
            used.add(best.tid)
            frame_log.append([round(det["cx"], 4), round(det["cy"], 4), round(det["w"], 4), round(det["h"], 4),
                              round(det["score"], 3), round(det["yaw"], 2), best.tid])

            # Remember the clearest frame of the track for the face embedding.
            q = det["w"] * det["h"] * det["score"] * max(0.1, 1.0 - abs(det["yaw"]) * 0.8)
            if q > best.best_q * 1.1:
                small_frame = frame if W <= 960 else cv2.resize(frame, (960, int(H * 960 / W)), interpolation=cv2.INTER_AREA)
                # landmarks are in detection-image coords -> video coords -> small_frame coords
                k = (W / det_w) * (small_frame.shape[1] / W)
                best.best_q = q
                best.best_jpeg = cv2.imencode(".jpg", small_frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
                best.best_det = [v * k for v in det["det14"]]

        face_present.append((t, bool(dets)))
        if sample % log_every == 0:
            det_log.append([round(t, 3), frame_log])
        if best_frame_for_debug is None or len(dets) > best_frame_for_debug[0]:
            best_frame_for_debug = (len(dets), t, frame_log)
        if sample % 60 == 0:
            progress("faces", min(0.99, sample / max(1, n_samples)), f"人脸检测 {t:5.1f}s / {duration:.1f}s")
        idx += 1
        sample += 1
    cap.release()
    progress("faces", 1.0, f"人脸检测完成，共 {len(tracks)} 条原始轨迹")

    cuts, freeze_runs, thr = detect_cuts_freezes(diffs, duration, cfg["cuts"])

    # Split tracks at cuts and drop noise (short blips + static logos/avatars).
    min_frames = int(cfg["reid"]["min_track_frames"])
    final = []
    for tr in tracks:
        pieces, cur = [], []
        for b in tr.boxes:
            if cur and any(cur[-1][0] < c <= b[0] for c in cuts):
                pieces.append(cur)
                cur = []
            cur.append(b)
        if cur:
            pieces.append(cur)
        for p in pieces:
            if len(p) < min_frames:
                continue
            arr = np.array([[b[1], b[2]] for b in p], dtype=np.float64)
            static = len(p) >= 15 and arr[:, 0].std() < 0.003 and arr[:, 1].std() < 0.003
            if static:
                continue  # a watermark / logo detected as a face never moves
            final.append({
                "boxes": p,
                "best_jpeg": tr.best_jpeg,
                "best_det": tr.best_det,
                "old_tid": tr.tid,
                "shot": shot_index(p[0][0], cuts),
            })
    # Detect outro from filtered real tracks so brief false positives on outro avatars
    # (e.g. Douyin creator cards) do not keep the outro card alive as active content.
    real_face_times = {round(b[0], 4) for tr in final for b in tr["boxes"]}
    clean_present = [(t, round(t, 4) in real_face_times) for t, _ in face_present] if final else face_present
    outro = detect_outro(cuts, clean_present, freeze_runs, duration)
    # A track split across shots yields several new ids; remap detections by (old id, time).
    tid_by_time = {}
    for new_id, tr in enumerate(final):
        for b in tr["boxes"]:
            tid_by_time[(tr["old_tid"], round(b[0], 4))] = new_id
    kept_old = {tr["old_tid"] for tr in final}
    detections = []
    for t, log in det_log:
        rows = []
        for d in log:
            if d[6] not in kept_old:
                continue
            key = (d[6], round(t, 4))
            tid = tid_by_time.get(key)
            if tid is None:
                # logged frame was not a detection frame (step>1): nearest box of same old track in same shot
                cands = [k for k in tid_by_time if k[0] == d[6] and abs(k[1] - t) <= 0.2]
                tid = tid_by_time[min(cands, key=lambda k: abs(k[1] - t))] if cands else None
            if tid is not None:
                rows.append(d[:6] + [tid])
        detections.append([t, rows])

    tracks_out = []
    for new_id, tr in enumerate(final):
        boxes = [[b[0], round(b[1], 4), round(b[2], 4), round(b[3], 4), round(b[4], 4), round(b[5], 3), round(b[6], 3), round(b[7], 4)] for b in tr["boxes"]]
        tracks_out.append({
            "id": new_id, "shot": tr["shot"], "n": len(boxes),
            "first_t": boxes[0][0], "last_t": boxes[-1][0],
            "boxes": boxes,
            "_best_jpeg": tr["best_jpeg"], "_best_det": tr["best_det"],
        })

    persons, reid_mode = cluster_persons(tracks_out, cfg)
    _write_person_thumbs(video_path, job_dir, tracks_out, persons, meta)

    faces = {
        "video": Path(video_path).name,
        "width": W, "height": H, "fps": fps, "duration": duration,
        "step": step, "n_samples": n_samples,
        "cuts": cuts, "freeze_runs": freeze_runs, "outro_start": outro,
        "shots": shots_list(duration, cuts),
        "diff_threshold": thr,
        "reid": reid_mode,
        "tracks": [{k: v for k, v in tr.items() if not k.startswith("_")} for tr in tracks_out],
        "detections": detections,
        "persons": persons,
    }
    with open(job_dir / "faces.json", "w", encoding="utf-8") as f:
        json.dump(faces, f, ensure_ascii=False, separators=(",", ":"))

    # Debug overlay: the frame with the most faces.
    if best_frame_for_debug and best_frame_for_debug[2]:
        frames = probe.grab_frames(video_path, [best_frame_for_debug[1]], meta)
        fr = frames.get(round(best_frame_for_debug[1], 3))
        if fr is not None:
            for d in best_frame_for_debug[2]:
                x0, y0 = int((d[0] - d[2] / 2) * W), int((d[1] - d[3] / 2) * H)
                cv2.rectangle(fr, (x0, y0), (int(x0 + d[2] * W), int(y0 + d[3] * H)), (100, 240, 120), 3)
                cv2.putText(fr, f"t{d[6]}", (x0, max(20, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 240, 120), 2)
            probe.write_image(job_dir / "debug_dets.jpg", fr, quality=85)
    return faces


# ------------------------------------------------------------------------- persons
def _cluster_sface(tracks, cfg):
    recognizer = cv2.FaceRecognizerSF.create(str(assets.ensure_model(assets.SFACE)), "")
    feats = {}
    for tr in tracks:
        if tr["_best_jpeg"] is None or tr["n"] < 8:
            continue
        med_h = float(np.median([b[4] for b in tr["boxes"]]))
        if med_h < REID_MIN_FACE_H:
            continue  # too small to embed reliably; stays its own person
        img = cv2.imdecode(tr["_best_jpeg"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        try:
            aligned = recognizer.alignCrop(img, np.array(tr["_best_det"][:14], dtype=np.float32))
            feats[tr["id"]] = recognizer.feature(aligned)
        except cv2.error:
            continue
    return feats, recognizer


def _cluster_heuristic(tracks):
    """Fallback: same seat (position + size) across different shots."""
    keys = {}
    for tr in tracks:
        boxes = np.array([b[1:5] for b in tr["boxes"]], dtype=np.float64)
        keys[tr["id"]] = np.median(boxes, axis=0)
    return keys


def cluster_persons(tracks, cfg):
    thr = float(cfg["reid"]["threshold"])
    parent = {tr["id"]: tr["id"] for tr in tracks}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    mode = "none"
    try:
        feats, recognizer = _cluster_sface(tracks, cfg)
    except Exception:  # noqa: BLE001 - model missing or unreadable -> heuristic
        feats, recognizer = {}, None
    if feats:
        mode = "sface"
        ids = list(feats)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                if float(recognizer.match(feats[ids[i]], feats[ids[j]], _COSINE)) > thr:
                    union(ids[i], ids[j])
    if not feats:
        mode = "heuristic"
        keys = _cluster_heuristic(tracks)
        ids = list(keys)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = keys[ids[i]], keys[ids[j]]
                sa = next(t for t in tracks if t["id"] == ids[i])
                sb = next(t for t in tracks if t["id"] == ids[j])
                if sa["shot"] == sb["shot"]:
                    continue
                if (abs(a[0] - b[0]) < 0.12 and abs(a[1] - b[1]) < 0.15
                        and 0.6 < a[2] / max(b[2], 1e-6) < 1.67):
                    union(ids[i], ids[j])

    groups = {}
    for tr in tracks:
        groups.setdefault(find(tr["id"]), []).append(tr["id"])

    persons = []
    for pid, (root, tids) in enumerate(sorted(groups.items()), start=1):
        trs = [t for t in tracks if t["id"] in tids]
        trs.sort(key=lambda t: t["first_t"])
        areas = np.median([b[3] * b[4] for t in trs for b in t["boxes"][:: max(1, len(t["boxes"]) // 10)]]) if trs else 0.0
        cx = float(np.median([b[1] for t in trs for b in t["boxes"][:: max(1, len(t["boxes"]) // 10)]]))
        cy = float(np.median([b[2] for t in trs for b in t["boxes"][:: max(1, len(t["boxes"]) // 10)]]))
        span = sum(t["last_t"] - t["first_t"] for t in trs)
        centrality = 1.0 - 0.6 * math.hypot(cx - 0.5, cy - 0.5)
        best = max(trs, key=lambda t: max(b[3] * b[4] * b[5] for b in t["boxes"]))
        bb = max(best["boxes"], key=lambda b: b[3] * b[4] * b[5])
        persons.append({
            "id": pid, "tracks": tids, "shots": sorted({t["shot"] for t in trs}),
            "span": round(span, 3), "area": round(float(areas), 5),
            "centrality": round(centrality, 3),
            "score": round((span ** 0.7) * (float(areas) ** 0.5) * centrality, 4),
            # minor = brief/tiny appearance: hidden from the click list, still box-selectable
            "minor": (span < 1.5 and float(areas) < 0.01) or float(areas) < 0.004,
            "best": {"t": bb[0], "box": [bb[1], bb[2], bb[3], bb[4]], "track": best["id"]},
            "first_t": trs[0]["first_t"], "last_t": trs[-1]["last_t"],
            "thumbs": [],
        })
    persons.sort(key=lambda p: -p["score"])
    for i, p in enumerate(persons, start=1):
        p["id"] = i
    return persons, mode


def _face_crop(frame, box, scale=1.8, size=128):
    H, W = frame.shape[:2]
    cx, cy = (box[0] - box[2] / 2) * W, (box[1] - box[3] / 2) * H
    bw, bh = box[2] * W, box[3] * H
    side = int(max(bw, bh) * scale)
    x0 = int(min(max(0, cx + bw / 2 - side / 2), max(0, W - side)))
    y0 = int(min(max(0, cy + bh / 2 - side / 2), max(0, H - side)))
    side = min(side, W - x0, H - y0)
    if side <= 0:
        return None
    crop = frame[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def _write_person_thumbs(video_path, job_dir, tracks, persons, meta, per_person=6):
    by_id = {t["id"]: t for t in tracks}
    wanted = []   # (t, box, out_name, person_id)
    for p in persons:
        b = p["best"]
        wanted.append((b["t"], b["box"], f"p{p['id']}.jpg", p["id"]))
        if p.get("minor"):
            continue  # one thumbnail is enough for tiny background faces
        t0, t1 = p["first_t"], p["last_t"]
        for k in range(per_person):
            tt = t0 + (t1 - t0) * (k + 0.5) / per_person if t1 > t0 else t0
            # nearest box among this person's tracks
            cands = [(abs(bb[0] - tt), bb) for tid in p["tracks"] for bb in by_id[tid]["boxes"]]
            if not cands:
                continue
            _, bb = min(cands, key=lambda c: c[0])
            wanted.append((bb[0], [bb[1], bb[2], bb[3], bb[4]], f"p{p['id']}_{k}.jpg", p["id"]))
    frames = probe.grab_frames(video_path, [w[0] for w in wanted], meta)
    thumbs = {p["id"]: [] for p in persons}
    for t, box, name, pid in wanted:
        fr = frames.get(round(float(t), 3))
        if fr is None:
            continue
        crop = _face_crop(fr, box)
        if crop is None:
            continue
        probe.write_image(job_dir / "persons" / name, crop, quality=88)
        if "_" in name:
            thumbs[pid].append(f"persons/{name}")
    for p in persons:
        p["thumbs"] = thumbs.get(p["id"], [])


def compose_subjects_sheet(job_dir, faces, out_name="subjects.jpg"):
    """Contact sheet for the CLI: one row per person with its thumbnails."""
    job_dir = Path(job_dir)
    persons = faces["persons"]
    if not persons:
        return None
    tile, cols = 128, max(6, 1 + max(len(p["thumbs"]) for p in persons))
    rows = len(persons)
    sheet = np.full((rows * (tile + 8), cols * (tile + 8), 3), 18, dtype=np.uint8)
    for r, p in enumerate(persons):
        x = 8
        for name in [f"p{p['id']}.jpg"] + p["thumbs"]:
            img = probe.read_image(job_dir / "persons" / Path(name).name)
            if img is None:
                continue
            y = r * (tile + 8) + 8
            sheet[y:y + tile, x:x + tile] = img
            x += tile + 8
        cv2.putText(sheet, f"#{p['id']} score={p['score']:.3f} tracks={p['tracks']}", (x + 6, r * (tile + 8) + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
    out = job_dir / out_name
    probe.write_image(out, sheet, quality=88)
    return out


# --------------------------------------------------------------------- subject track
def _smooth_series(vals, alpha):
    if len(vals) < 2:
        return vals[:]
    fwd = vals[:]
    for k in range(1, len(fwd)):
        fwd[k] = fwd[k - 1] * (1 - alpha) + vals[k] * alpha
    bwd = vals[:]
    for k in range(len(bwd) - 2, -1, -1):
        bwd[k] = bwd[k + 1] * (1 - alpha) + vals[k] * alpha
    return [(fwd[k] + bwd[k]) * 0.5 for k in range(len(vals))]


def build_subject_track(faces, track_ids, cfg=None):
    """track.json for the chosen tracks: same schema the deck has always consumed."""
    fps, step, duration = faces["fps"], faces["step"], faces["duration"]
    n = int(faces.get("n_samples") or math.ceil(duration * fps / step))
    cuts, outro = faces["cuts"], faces["outro_start"]
    chosen = set(int(t) for t in track_ids)

    raw = [None] * n
    for tr in faces["tracks"]:
        if tr["id"] not in chosen:
            continue
        for b in tr["boxes"]:
            k = int(round(b[0] * fps / step))
            if 0 <= k < n and (raw[k] is None or b[5] > raw[k][5]):
                raw[k] = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] if len(b) > 7 else 0.0]
    series = [[k * step / fps, None, None, None, None, 0.0, 0.0, 0.0] for k in range(n)]  # full precision, rounded on output
    for k, r in enumerate(raw):
        if r is not None:
            series[k] = list(r)

    cut_set = [c for c in cuts if c < outro]

    def same_segment(t1, t2):
        return not any(t1 < c <= t2 for c in cut_set)

    # Interpolate short gaps (before the outro, never across a cut).
    i = 0
    while i < n:
        if series[i][0] >= outro - 0.05:
            break
        if series[i][1] is None:
            j = i
            while j < n and series[j][1] is None and series[j][0] < outro - 0.05:
                j += 1
            left = i - 1 if i > 0 and series[i - 1][1] is not None and same_segment(series[i - 1][0], series[i][0]) else None
            right = j if j < n and series[j][1] is not None and same_segment(series[j - 1][0], series[j][0]) else None
            if left is not None and right is not None:
                dt = series[right][0] - series[left][0]
                if dt <= 2.5:
                    for k in range(i, j):
                        a = (series[k][0] - series[left][0]) / dt
                        for col in (1, 2, 3, 4, 6):
                            series[k][col] = series[left][col] * (1 - a) + series[right][col] * a
                        series[k][5] = 0.35
            elif left is not None and (series[j - 1][0] - series[left][0]) <= 0.6:
                for k in range(i, j):
                    for col in (1, 2, 3, 4, 6):
                        series[k][col] = series[left][col]
                    series[k][5] = 0.3
            elif right is not None and (series[right][0] - series[i][0]) <= 0.6:
                for k in range(i, j):
                    for col in (1, 2, 3, 4, 6):
                        series[k][col] = series[right][col]
                    series[k][5] = 0.3
            i = j
        else:
            i += 1

    # Bidirectional EMA per contiguous run inside a shot (zero phase lag).
    runs, cur = [], []
    for k in range(n):
        ok = series[k][1] is not None and (not cur or same_segment(series[cur[-1]][0], series[k][0]))
        if ok:
            cur.append(k)
        else:
            if cur:
                runs.append(cur)
            cur = [k] if series[k][1] is not None else []
    if cur:
        runs.append(cur)
    base_alpha = [(1, 0.24), (2, 0.24), (3, 0.16), (4, 0.16), (6, 0.20), (7, 0.30)]
    for run in runs:
        if len(run) < 2:
            continue
        for col, a in base_alpha:
            alpha = min(0.6, 1.0 - (1.0 - a) ** step)
            sm = _smooth_series([series[k][col] for k in run], alpha)
            for m, k in enumerate(run):
                series[k][col] = sm[m]

    # Downsample to ~15 Hz with the padding the deck's corner brackets expect.
    out_step = max(1, int(round(fps / 15.0 / step)))
    samples = []
    motion = []
    for k in range(0, n, out_step):
        r = series[k]
        if r[1] is None:
            samples.append([round(float(r[0]), 3), None])
            motion.append([round(float(r[0]), 3), 0.0])
            continue
        cx, cy, nw, nh = r[1], r[2], r[3], r[4]
        pad_w, pad_h = nw * 1.32, nh * 1.30
        x0 = max(0.0, cx - pad_w * 0.5)
        y0 = max(0.0, cy - pad_h * 0.52)
        samples.append([
            round(float(r[0]), 3),
            [round(float(x0), 4), round(float(y0), 4), round(float(min(1.0 - x0, pad_w)), 4), round(float(min(1.0 - y0, pad_h)), 4)],
            round(float(r[6]), 2),
        ])
        motion.append([round(float(r[0]), 3), round(float(r[7]), 4)])

    return {
        "video": faces["video"], "width": faces["width"], "height": faces["height"],
        "fps": round(fps, 3), "duration": round(duration, 3),
        "cuts": cuts, "freeze_runs": faces["freeze_runs"], "outro_start": outro,
        "shots": faces.get("shots", []),
        "samples": samples,
        "motion": motion,
        "subject": {"tracks": sorted(chosen)},
    }
