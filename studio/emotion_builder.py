"""Assemble emotion_data.json in exactly the schema the observation deck consumes."""
from __future__ import annotations

import time

from studio import dimensions
from studio.keyframes import content_len
from studio.llm.analyze import OUTRO_WEIGHTS
from studio.llm.parse import smooth_scores


def _default_result():
    return {"scores": dimensions.normalize_100({"calm": 70, "focused": 20, "amused": 10}), "drama": 15,
            "comment": "情绪平稳", "quote": "（无台词）", "face": "—", "voice": "—", "buddy": "—"}


def _build_kf_list(kfs, results, faces, cfg):
    freeze_runs = faces.get("freeze_runs") or []
    ok_indices = [i for i, r in enumerate(results) if r and r.get("scores")]
    resolved = []
    for i, r in enumerate(results):
        if r and r.get("scores"):
            resolved.append({**r, "scores": dimensions.normalize_100(r["scores"]), "low_confidence": False})
        else:
            if ok_indices:
                ti = float(kfs[i]["t"])
                nearest_i = min(ok_indices, key=lambda j: abs(float(kfs[j]["t"]) - ti))
                base = dict(results[nearest_i])
            else:
                base = _default_result()
            base = {**base, "scores": dimensions.normalize_100(base["scores"])}
            resolved.append({**base, "comment": (base.get("comment") or "情绪延续")[:52] + "（推断）", "low_confidence": True})

    scores_list = smooth_scores(
        [r["scores"] for r in resolved],
        cfg["keyframes"].get("smoothing", 1),
        times=[float(kf["t"]) for kf in kfs],
        cuts=faces.get("cuts") or [],
        mask=[not r.get("low_confidence") for r in resolved],
    )

    keyframes = []
    for kf, r, sc in zip(kfs, resolved, scores_list):
        t = round(float(kf["t"]), 3)
        val, aro = dimensions.derive_va(sc)
        top = max(dimensions.DIM_IDS, key=lambda k: sc[k])
        comment = r.get("comment") or f"情绪以「{dimensions.DIM_MAP[top]['label']}」为主"
        keyframes.append({
            "t": t,
            "scores": sc,
            "valence": val,
            "arousal": aro,
            "drama": int(r.get("drama", 30)),
            "comment": comment,
            "quote": r.get("quote") or "（无台词）",
            "face": r.get("face") or "—",
            "voice": r.get("voice") or "—",
            "buddy": r.get("buddy") or "—",
            "active": True,
            "freeze": any(a <= t < b for a, b in freeze_runs),
            "outro": False,
            **({"audio_emotion": r["audio_emotion"]} if r.get("audio_emotion") else {}),
            **({"low_confidence": True} if r.get("low_confidence") else {}),
        })

    if faces["outro_start"] < faces["duration"] - 0.3:
        sc = dimensions.normalize_100(OUTRO_WEIGHTS)
        val, aro = dimensions.derive_va(sc)
        keyframes.append({
            "t": round(faces["outro_start"], 3), "scores": sc, "valence": val, "arousal": aro, "drama": 10,
            "comment": "进入片尾页，人脸追踪与情绪采样已自动收起", "quote": "（片尾）",
            "face": "片尾转场 · 无人物画面", "voice": "—", "buddy": "—",
            "active": False, "freeze": False, "outro": True,
        })
    return keyframes, sum(1 for k in keyframes if k.get("low_confidence"))


def build(kfs, results, global_info, faces, cfg, meta=None):
    """kfs / results are index-aligned; results may contain None for failed calls."""
    content = content_len(faces)
    keyframes, low_cnt = _build_kf_list(kfs, results, faces, cfg)

    author = (global_info.get("author") or "").strip()
    source_note = (f"{author} · " if author else "") + f"{faces['duration']:.1f} 秒 · {faces['width']}×{faces['height']}"
    return {
        "title": global_info.get("title") or "情绪观察",
        "subtitle": global_info.get("subtitle") or "结合面部表情、台词内容与语气起伏的主观估计 · 由多模态大模型自动生成",
        "sourceNote": source_note,
        "dimensions": dimensions.DIMENSIONS,
        "groups": dimensions.GROUPS,
        "chapters": global_info.get("chapters") or [],
        "stageLabels": global_info.get("stage_labels") or {},
        "keyframes": keyframes,
        "meta": {
            "video": faces["video"], "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "content_seconds": round(content, 2), "model": (meta or {}).get("model", ""),
            "vision": (meta or {}).get("vision", ""), "errors": (meta or {}).get("errors", ""),
            "low_confidence": low_cnt,
            "calibrated": int((meta or {}).get("calibrated", 0)),
            **({"realtime_asr": meta["realtime_asr"]} if (meta or {}).get("realtime_asr") else {}),
        },
    }


def build_dual(kfs, res_a, res_b, global_info, faces, cfg, meta=None):
    """Build backward-compatible dual-subject emotion_data.json (top-level mirrors A, subjects holds A & B)."""
    data = build(kfs, res_a, global_info, faces, cfg, meta=meta)
    kfs_b, low_b = _build_kf_list(kfs, res_b, faces, cfg)
    data["subjects"] = [
        {"id": "A", "label": "人物 A", "color": "#4ade80", "keyframes": data["keyframes"]},
        {"id": "B", "label": "人物 B", "color": "#38bdf8", "keyframes": kfs_b},
    ]
    data["meta"]["dual"] = True
    data["meta"]["low_confidence_b"] = low_b
    return data
