"""Keyframe selection under a budget, and the context bundle the LLM receives per keyframe.

Selection is a slot sampler driven by an "interest" curve (loudness z-score,
subject face-motion z-score, speech presence, face visibility) with a few
forced moments (start, every cut, every freeze, the last beat before the outro).
Each chosen time is then packed with stills, a face crop and structured cues.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from studio import features, probe

RES = 0.1  # resolution of the dense curves (seconds)
_OFFSETS = {1: [0.0], 2: [-0.15, 0.15], 3: [-0.3, 0.0, 0.3], 4: [-0.45, -0.15, 0.15, 0.45]}
_PUNCT = "，。！？、；：“”‘’（）《》…—,.!?;:\"'() \n\t"


def _lookup(pairs, default=0.0):
    if not pairs:
        return lambda t: default
    ts = np.array([p[0] for p in pairs], dtype=np.float64)
    vs = np.array([p[1] for p in pairs], dtype=np.float64)
    return lambda t: float(np.interp(t, ts, vs))


def sample_track(track, t):
    """(box, yaw) of the subject at time t by linear interpolation, or None."""
    s = track.get("samples") or []
    if not s or t >= track.get("outro_start", track["duration"]) - 0.04:
        return None
    lo = 0
    for k in range(len(s)):
        if s[k][0] <= t:
            lo = k
        else:
            break
    a = s[lo]
    b = s[min(len(s) - 1, lo + 1)]
    if not a[1]:
        return None
    if a is b or not b[1] or any(a[0] < c <= b[0] for c in track.get("cuts", [])):
        return a[1], a[2] if len(a) > 2 else 0.0
    p = (t - a[0]) / max(1e-6, b[0] - a[0])
    box = [a[1][i] + (b[1][i] - a[1][i]) * p for i in range(4)]
    yaw = (a[2] if len(a) > 2 else 0.0) + ((b[2] if len(b) > 2 else 0.0) - (a[2] if len(a) > 2 else 0.0)) * p
    return box, yaw


def segment_at(asr, t, tol=0.0):
    for i, s in enumerate(asr.get("segments") or []):
        if s["start"] - tol <= t <= s["end"] + tol:
            return i
    return None


def _z(vals):
    v = np.asarray(vals, dtype=np.float64)
    sd = float(v.std())
    return (v - float(v.mean())) / (sd if sd > 1e-6 else 1.0)


def _expr_change_curve(track, ts):
    """L1 jump in 8-class FER+ probabilities over +-0.3 s (catches instant smile/shock/frown flips)."""
    series = track.get("expr") or []
    if len(series) < 3:
        return np.zeros(len(ts), dtype=np.float64)
    et = np.array([p[0] for p in series], dtype=np.float64)
    ep = np.array([p[1] for p in series], dtype=np.float64)
    if ep.ndim != 2:
        return np.zeros(len(ts), dtype=np.float64)
    before = np.column_stack([np.interp(ts - 0.3, et, ep[:, j]) for j in range(ep.shape[1])])
    after = np.column_stack([np.interp(ts + 0.3, et, ep[:, j]) for j in range(ep.shape[1])])
    return np.sum(np.abs(after - before), axis=1)


def select_keyframes(faces, track, asr, cfg, extra_track=None):
    kf_cfg = cfg["keyframes"]
    duration = faces["duration"]
    content_end = min(faces["outro_start"], duration)
    if content_end <= 0.6:
        return [{"t": round(min(0.1, duration / 2), 3), "why": "start", "score": 0.0, "shot": 0}]

    audio_z = probe.energy_lookup(asr.get("energy"))
    motion = _lookup(track.get("motion") or [])
    ts = np.arange(0.0, content_end, RES)
    a_raw = np.array([audio_z(t) for t in ts], dtype=np.float64)
    m_raw = _z([motion(t) for t in ts])
    a = np.clip(a_raw, 0, 3)
    speech = np.array([1.0 if segment_at(asr, t) is not None else 0.0 for t in ts])
    face = np.array([1.0 if sample_track(track, float(t)) else 0.0 for t in ts])
    expr = _lookup([(tt, 1.0 - p[0]) for tt, p in track.get("expr") or []])
    expr_vals = np.clip([expr(t) for t in ts], 0, 1)
    de = _expr_change_curve(track, ts)
    if extra_track:
        motion_b = _lookup(extra_track.get("motion") or [])
        m_raw = np.maximum(m_raw, _z([motion_b(t) for t in ts]))
        face_b = np.array([1.0 if sample_track(extra_track, float(t)) else 0.0 for t in ts])
        face = np.maximum(face, face_b)
        expr_b = _lookup([(tt, 1.0 - p[0]) for tt, p in extra_track.get("expr") or []])
        expr_vals = np.maximum(expr_vals, np.clip([expr_b(t) for t in ts], 0, 1))
        de = np.maximum(de, _expr_change_curve(extra_track, ts))
    m = np.clip(m_raw, 0, 3)
    interest = 1.15 * a + 0.8 * m + 2.5 * speech + 0.6 * face + 1.2 * expr_vals

    # Emotional change-point curve: loudness jump + motion jolt + FER+ distribution jump + speech onset.
    win = max(1, int(round(0.3 / RES)))
    da = np.zeros_like(ts)
    dm = np.zeros_like(ts)
    ds = np.zeros_like(ts)
    if len(ts) > 2 * win:
        da[win:-win] = np.abs(a_raw[2 * win:] - a_raw[:-2 * win])
        dm[win:-win] = np.abs(m_raw[2 * win:] - m_raw[:-2 * win])
        ds[win:-win] = np.maximum(0.0, speech[2 * win:] - speech[:-2 * win])
    change = 0.9 * np.clip(da, 0, 3) + 0.7 * np.clip(dm, 0, 3) + 2.2 * np.clip(de, 0, 2) + 1.2 * ds

    cuts = [c for c in faces["cuts"] if 0.3 < c < content_end - 0.6]
    freezes = [r[0] for r in faces.get("freeze_runs", []) if 0.3 < r[0] < content_end - 0.6]
    for c in cuts:  # transition frames right after a cut are not good stills
        interest[(ts > c) & (ts < c + 0.4)] -= 2.0
        change[(ts > max(0.0, c - 0.2)) & (ts < c + 0.25)] = 0.0
    for a_fz, b_fz in faces.get("freeze_runs", []):  # a frozen picture adds nothing after its first frame
        interest[(ts > a_fz + 0.3) & (ts < b_fz)] = -1e9
        change[(ts > a_fz + 0.3) & (ts < b_fz)] = -1e9

    per_s = float(kf_cfg.get("per_seconds", 4.5))
    if content_end < 15.0:
        per_s = min(per_s, 1.5)
    elif content_end < 60.0:
        per_s = min(per_s, 2.0)
    n_target = int(min(kf_cfg["budget"], max(5, round(content_end / per_s))))
    max_gap = float(kf_cfg.get("max_gap", 6.5))

    # Forced moments: start, end, freezes, and a capped set of highest-interest cuts
    # (in split-screen reaction videos the game half cuts constantly; without a cap,
    # silent transitions hijack the budget and starve actual spoken highlights).
    def _cut_score(c):
        t_c = min(max(c + 0.15, 0.05), content_end - 0.1)
        k_c = min(len(ts) - 1, max(0, int(t_c / RES)))
        near_speech = 1.5 if segment_at(asr, t_c, tol=0.5) is not None else 0.0
        has_face = 0.8 if face[k_c] > 0.5 else -1.0
        return float(interest[k_c]) + 0.5 * float(max(0.0, change[k_c])) + near_speech + has_face

    max_cuts = max(2, int(n_target * 0.25))
    chosen_cuts = cuts if len(cuts) <= max_cuts else sorted(sorted(cuts, key=_cut_score, reverse=True)[:max_cuts])

    max_freezes = max(2, int(n_target * 0.15))
    chosen_freezes = freezes[:max_freezes]

    forced = []
    first_face = next((float(t) for t, f in zip(ts, face) if f), None)
    forced.append((min(2.0, first_face if first_face is not None else 0.1), "start"))
    forced += [(c + 0.15, "cut") for c in chosen_cuts]
    forced += [(f + 0.1, "freeze") for f in chosen_freezes]
    t_end = content_end - 0.4
    if not any(a_fz <= t_end < b_fz for a_fz, b_fz in faces.get("freeze_runs", [])):
        forced.append((t_end, "end"))
    min_gap = float(kf_cfg.get("min_gap", 1.0))
    accepted = []
    triggers = {}
    for t, why in sorted(forced):
        t = round(float(min(max(t, 0.05), content_end - 0.1)), 3)
        if why != "start" and any(abs(t - u) < min_gap for u, _ in accepted):
            continue
        accepted.append((t, why))

    def _drift_to_speech(t):
        if segment_at(asr, t) is not None:
            return t
        segs = asr.get("segments") or []
        near = [s for s in segs if 0 < s["start"] - t <= 0.5]
        if near:
            return near[0]["start"] + 0.15
        near = [s for s in segs if 0 < t - s["end"] <= 0.3]
        if near:
            return near[-1]["end"] - 0.2
        return t

    # Reserve ~40% of remaining budget for emotional change-points (sudden laugh, yell, frown).
    rem = max(0, n_target - len(accepted))
    picks = []
    n_shifts = int(round(rem * 0.40)) if content_end >= 20.0 else 0
    if n_shifts > 0 and len(ts) >= 5:
        order = np.argsort(-change)
        for k in order:
            if len(picks) >= n_shifts:
                break
            if change[k] <= 1.1:
                break
            t = round(float(ts[k]), 3)
            if all(abs(t - u) >= min_gap for u, _ in accepted) and all(abs(t - u) >= min_gap for u, _ in picks):
                picks.append((t, "peak"))
                triggers[t] = "shift"

    # Slot picks fill remaining budget with the most interesting instant of each slot.
    n_slots = max(1, n_target - len(accepted) - len(picks))
    bounds = np.linspace(0, len(ts), n_slots + 1).astype(int)
    for i in range(n_slots):
        lo, hi = bounds[i], max(bounds[i] + 1, bounds[i + 1])
        k = lo + int(np.argmax(interest[lo:hi]))
        t = float(ts[k])
        if interest[k] <= 0.5:
            continue
        t = round(_drift_to_speech(t), 3)
        if all(abs(t - u) >= min_gap for u, _ in accepted) and all(abs(t - u) >= min_gap for u, _ in picks):
            picks.append((t, "peak"))
            triggers[t] = "slot"

    picks = picks[: max(0, n_target - len(accepted))]
    chosen = sorted(accepted + picks, key=lambda p: p[0])

    # Gap-fill pass: eliminate long blind spots (> max_gap) up to budget_cap.
    budget_cap = int(kf_cfg["budget"])
    fill_cap = max(n_target, budget_cap)
    if max_gap > 0 and len(ts) >= 3:
        while len(chosen) < fill_cap:
            worst = None
            for i in range(len(chosen) - 1):
                a_t, b_t = chosen[i][0], chosen[i + 1][0]
                gap = b_t - a_t
                if gap > max_gap and (worst is None or gap > worst[0]):
                    worst = (gap, a_t, b_t)
            if worst is None:
                break
            _, a_t, b_t = worst
            lo_t, hi_t = a_t + min_gap, b_t - min_gap
            if hi_t <= lo_t:
                break
            mask = (ts >= lo_t) & (ts <= hi_t) & (interest > -1e5)
            if not mask.any():
                break
            combo = np.where(mask, interest + 0.6 * np.maximum(0.0, change), -1e9)
            k = int(np.argmax(combo))
            if combo[k] <= -1e8:
                break
            t_new = round(float(ts[k]), 3)
            if any(abs(t_new - u) < min_gap for u, _ in chosen):
                break
            chosen.append((t_new, "peak"))
            triggers[t_new] = "gap"
            chosen.sort(key=lambda p: p[0])

    shots = faces.get("shots") or [{"start": 0.0, "end": duration}]
    out = []
    for t, why in chosen:
        k = min(len(ts) - 1, int(t / RES))
        shot = next((i for i, s in enumerate(shots) if s["start"] <= t < s["end"]), 0)
        item = {"t": round(float(t), 3), "why": why, "score": round(float(interest[k]), 3), "shot": shot}
        if t in triggers:
            item["trigger"] = triggers[t]
        out.append(item)
    for i, kf in enumerate(out):
        kf["idx"] = i
    return out


def _shot_clamp(faces, t_ref, t):
    shots = faces.get("shots") or []
    for s in shots:
        if s["start"] <= t_ref < s["end"]:
            return float(min(max(t, s["start"]), min(s["end"], faces["duration"]) - 0.05))
    return float(min(max(t, 0.0), faces["duration"] - 0.05))


def _face_crop(frame, box, size=256):
    """Crop around a normalised [x, y, w, h] box (all coordinates scaled to pixels first)."""
    H, W = frame.shape[:2]
    cx, cy = (box[0] + box[2] / 2) * W, (box[1] + box[3] / 2) * H
    bw, bh = box[2] * W * 1.15, box[3] * H * 1.15
    x0, y0 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
    x1, y1 = int(min(W, cx + bw / 2)), int(min(H, cy + bh / 2))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = frame[y0:y1, x0:x1]
    scale = size / max(crop.shape[0], crop.shape[1])
    return cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)


def pack_context(video_path, job_dir, kfs, track, asr, faces, cfg, progress=None, should_stop=None):
    """Grabs stills + face crops for every keyframe and attaches a structured context dict."""
    progress = progress or (lambda *a: None)
    job_dir = Path(job_dir)
    frames_dir = job_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    meta = probe.video_meta(video_path)
    kf_cfg = cfg["keyframes"]
    n_stills = max(1, min(4, int(kf_cfg.get("frames_per_kf", 3))))
    offsets = _OFFSETS[n_stills]
    width = int(kf_cfg.get("frame_width", 768))
    audio_z = probe.energy_lookup(asr.get("energy"))
    motion = _lookup(track.get("motion") or [])
    segs = asr.get("segments") or []
    cuts = faces["cuts"]
    freezes = [r[0] for r in faces.get("freeze_runs", [])]
    content = content_len(faces)
    # z-scored motion curve over the whole content, looked up per keyframe
    if track.get("motion"):
        ts_all = np.arange(0.0, content, RES)
        mz_curve = _lookup(list(zip(ts_all.tolist(), np.clip(_z([motion(t) for t in ts_all]), 0, 3).tolist())))
    else:
        mz_curve = None

    wanted = {}
    for kf in kfs:
        for o in offsets:
            wanted[round(_shot_clamp(faces, kf["t"], kf["t"] + o), 3)] = True
        wanted[round(_shot_clamp(faces, kf["t"], kf["t"]), 3)] = True
    frames = probe.grab_frames(video_path, sorted(wanted), meta)
    progress("keyframes", 0.6, "抽取关键帧画面…")

    for kf in kfs:
        if should_stop and should_stop():
            return None
        tag = f"kf_{kf['idx']:02d}"
        kf["frames"] = []
        mid = None
        for j, o in enumerate(offsets):
            tt = round(_shot_clamp(faces, kf["t"], kf["t"] + o), 3)
            img = frames.get(tt)
            if img is None:
                continue
            h = int(img.shape[0] * width / img.shape[1])
            small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
            name = f"frames/{tag}_{j}.jpg"
            probe.write_image(job_dir / name, small, quality=82)
            kf["frames"].append({"t": tt, "path": name})
            if o == 0.0:
                mid = img
        if mid is None and kf["frames"]:
            mid = frames.get(kf["frames"][-1]["t"])

        t = kf["t"]
        kf["thumb"] = None
        kf["face_crop"] = None
        st = sample_track(track, t)
        if mid is not None:
            th = int(mid.shape[0] * 320 / mid.shape[1])
            probe.write_image(job_dir / f"frames/{tag}_thumb.jpg", cv2.resize(mid, (320, th), interpolation=cv2.INTER_AREA), quality=80)
            kf["thumb"] = f"frames/{tag}_thumb.jpg"
            if st is not None:
                crop = _face_crop(mid, st[0])
                if crop is not None:
                    probe.write_image(job_dir / f"frames/{tag}_face.jpg", crop, quality=86)
                    kf["face_crop"] = f"frames/{tag}_face.jpg"

        seg_i = segment_at(asr, t, tol=0.5)
        seg = segs[seg_i] if seg_i is not None else None
        expr_summary = features.expression_summary(features.expression_at(track.get("expr"), t))
        st_prev = sample_track(track, max(0.0, t - 1.5))
        yaw = st[1] if st else None
        words = [{"word": w["word"], "start": w["start"], "end": w["end"]}
                 for s in segs for w in s.get("words", []) if t - 1.5 <= w["start"] <= t + 1.5]
        lo_k, hi_k = max(0, int((t - 0.5) / RES)), int((t + 0.5) / RES)
        events = []
        for c in cuts:
            if abs(t - c) <= 0.6:
                events.append(f"切镜@{c:.2f}s")
        for fz in freezes:
            if abs(t - fz) <= 0.6:
                events.append(f"定格@{fz:.2f}s")
        kf["context"] = {
            "t": round(t, 2),
            "shot": kf.get("shot", 0),
            "face_visible": st is not None,
            "segment": None if seg is None else {"start": seg["start"], "end": seg["end"], "text": seg["text"]},
            "prev_line": segs[seg_i - 1]["text"] if seg is not None and seg_i > 0 else "",
            "next_line": segs[seg_i + 1]["text"] if seg is not None and seg_i + 1 < len(segs) else "",
            "words_near": words,
            "speech_rate_cps": (round(len("".join(ch for ch in seg["text"] if ch not in _PUNCT)) / max(0.2, seg["end"] - seg["start"]), 2) if seg else None),
            "audio_z": round(audio_z(t), 2),
            "audio_z_peak_1s": round(max(audio_z(lo_k * RES + i * RES) for i in range(max(1, hi_k - lo_k))), 2),
            "motion_z": None if mz_curve is None else round(mz_curve(t), 2),
            "yaw": None if yaw is None else round(yaw, 2),
            "yaw_delta_1p5s": None if (yaw is None or st_prev is None) else round(yaw - st_prev[1], 2),
            "box_scale_delta_1p5s": None if (st is None or st_prev is None) else round(math.sqrt((st[0][2] * st[0][3]) / max(1e-6, st_prev[0][2] * st_prev[0][3])) - 1.0, 3),
            "events": events,
            # cues that let a text-only model judge without pictures
            "expr": expr_summary,
            "expr_intensity": None if expr_summary is None else expr_summary["intensity"],
            "prosody": (seg.get("prosody") or None) if seg else None,
            "pitch_ratio": features.pitch_ratio_at(asr, t),
            "lang": features.linguistic_tags(seg["text"], [s["text"] for s in segs[:seg_i]]) if seg else [],
        }
    features.add_ranks(kfs)
    progress("keyframes", 1.0, f"关键帧 {len(kfs)} 个已就绪")
    return kfs


def content_len(faces):
    return min(faces["outro_start"], faces["duration"])


def write_filmstrip(job_dir, kfs, cols=None, tile_w=360, max_tiles=30):
    job_dir = Path(job_dir)
    sampled = kfs
    if len(kfs) > max_tiles:
        idxs = np.linspace(0, len(kfs) - 1, max_tiles).round().astype(int)
        sampled = [kfs[i] for i in idxs]
    if cols is None:
        cols = 5 if len(sampled) > 20 else 4
    tiles = []
    for kf in sampled:
        img = probe.read_image(job_dir / kf["thumb"]) if kf.get("thumb") else None
        if img is None:
            continue
        h = int(img.shape[0] * tile_w / img.shape[1])
        img = cv2.resize(img, (tile_w, h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (168, 30), (11, 13, 17), -1)
        cv2.putText(img, f"#{kf['idx']:02d} {kf['t']:.2f}s {kf['why']}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (241, 245, 249), 2)
        tiles.append(img)
    if not tiles:
        return None
    rows = math.ceil(len(tiles) / cols)
    th, tw = tiles[0].shape[:2]
    sheet = np.full((rows * (th + 6), cols * (tw + 6), 3), 18, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * (th + 6):r * (th + 6) + th, c * (tw + 6):c * (tw + 6) + tw] = tile
    out = job_dir / "filmstrip.jpg"
    probe.write_image(out, sheet, quality=85)
    return out


def save_keyframes(job_dir, kfs):
    with open(Path(job_dir) / "keyframes.json", "w", encoding="utf-8") as f:
        json.dump(kfs, f, ensure_ascii=False, indent=1)
