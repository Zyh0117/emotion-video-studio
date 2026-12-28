"""Turn raw model text into validated structures, with deterministic fallbacks."""
from __future__ import annotations

import json
import re

from studio import dimensions

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.S)
_WS = re.compile(r"\s+")


def extract_json(text):
    """Parse the first JSON object in `text`, tolerating code fences and trailing commas."""
    if not text or not isinstance(text, str):
        return None
    t = _FENCE.sub("", text.strip())
    for candidate in (t,):
        try:
            return json.loads(candidate)
        except ValueError:
            pass
    s, e = t.find("{"), t.rfind("}")
    if s == -1 or e <= s:
        return None
    frag = t[s:e + 1]
    try:
        return json.loads(frag)
    except ValueError:
        pass
    try:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", frag))
    except ValueError:
        return None


def _str(v, limit, default=""):
    if v is None:
        return default
    s = _WS.sub(" ", str(v)).strip()
    return s[:limit] if s else default


def _int(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return default


_PLACEHOLDERS = {"无", "未知", "none", "n/a", "na", "null", "暂无", "-", "—", "unknown", "无画面"}


def _clean_opt(v, limit, default=""):
    s = _str(v, limit, "")
    if not s or s.lower() in _PLACEHOLDERS:
        return default
    return s


def weights_from(raw):
    """Accept {id|label: w}, or [{"id"/"label"/"name": ..., "weight"/"value"/"score": ...}, ...]."""
    out = {}
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list):
        items = []
        for it in raw:
            if isinstance(it, dict):
                key = it.get("id") or it.get("label") or it.get("name") or it.get("dimension")
                val = it.get("weight", it.get("value", it.get("score", it.get("percent"))))
                items.append((key, val))
    else:
        items = []
    for key, val in items:
        if key is None:
            continue
        dim_id = dimensions.ALIASES.get(str(key).strip().lower()) or dimensions.ALIASES.get(str(key).strip())
        try:
            if isinstance(val, str):
                val = val.strip().rstrip("%")
            w = float(val)
        except (TypeError, ValueError):
            continue
        if dim_id and w > 0:
            out[dim_id] = out.get(dim_id, 0.0) + w
    return out


def parse_keyframe(obj, context=None):
    """Validated keyframe dict or None. `scores` always sums to 100."""
    if not isinstance(obj, dict):
        return None
    weights = obj.get("weights") or obj.get("scores") or obj.get("emotion") or obj.get("分布")
    if not isinstance(weights, (dict, list)):
        weights = {k: v for k, v in obj.items() if k in dimensions.ALIASES}
    w = weights_from(weights)
    if not w:
        return None
    scores = dimensions.normalize_100(w)
    quote = _str(obj.get("quote") or obj.get("台词"), 80, "（无台词）")
    return {
        "scores": scores,
        "drama": _int(obj.get("drama"), 0, 100, 30),
        "comment": _str(obj.get("comment") or obj.get("解说"), 60, ""),
        "quote": quote,
        "face": _str(obj.get("face") or obj.get("面部"), 80, "—"),
        "voice": _str(obj.get("voice") or obj.get("语气"), 80, "—"),
        "buddy": _str(obj.get("buddy") or obj.get("他人反应"), 60, "—"),
    }


def parse_global(obj, faces):
    """Validated global info: title / subtitle / author / summary / chapters / stage_labels."""
    content = min(faces["outro_start"], faces["duration"])
    g = obj if isinstance(obj, dict) else {}
    chapters = []
    for ch in g.get("chapters") or []:
        if not isinstance(ch, dict):
            continue
        try:
            t = float(ch.get("t", ch.get("time", ch.get("start"))))
        except (TypeError, ValueError):
            continue
        chapters.append({"t": round(max(0.0, min(content, t)), 2), "label": _str(ch.get("label"), 8, ""), "tag": _str(ch.get("tag"), 16, "")})
    chapters = [c for c in chapters if c["label"]]
    chapters.sort(key=lambda c: c["t"])
    deduped = []
    for c in chapters:
        if deduped and c["t"] - deduped[-1]["t"] < 1.0:
            continue
        deduped.append(c)
    if deduped:
        deduped[0]["t"] = 0.0
    labels = g.get("stage_labels") if isinstance(g.get("stage_labels"), dict) else {}
    sl_cut = _clean_opt(labels.get("cut"), 12, "切镜转场")
    sl_frz = _clean_opt(labels.get("freeze"), 12, "画面定格")
    sl_out = _clean_opt(labels.get("outro"), 12, "片尾页 · 已暂停采样")
    if sl_cut == sl_frz == sl_out:
        sl_cut, sl_frz, sl_out = "切镜转场", "画面定格", "片尾页 · 已暂停采样"
    return {
        "title": _clean_opt(g.get("title"), 30, ""),
        "subtitle": _clean_opt(g.get("subtitle"), 40, ""),
        "author": _clean_opt(g.get("author"), 20, ""),
        "summary": _clean_opt(g.get("summary"), 240, ""),
        "chapters": deduped,
        "stage_labels": {"cut": sl_cut, "freeze": sl_frz, "outro": sl_out},
    }


def smooth_scores(score_list, passes=1, times=None, cuts=None, mask=None, max_gap=5.0):
    """Shot-aware 3-tap smoothing over time, re-normalised to 100.

    When `times` is supplied, keyframes are never blended across shot cuts,
    across gaps longer than `max_gap` seconds, or with masked (`low_confidence`
    / outro) neighbours — preventing calm outro or next-shot frames from
    flipping the dominant emotion of a highlight moment.
    """
    out = [None if s is None else dict(s) for s in score_list]
    cut_list = list(cuts or [])

    def _can_pair(a, b):
        if times is None:
            return True
        ta, tb = float(times[a]), float(times[b])
        if tb - ta > max_gap:
            return False
        return not any(ta < c <= tb for c in cut_list)

    for _ in range(max(0, int(passes))):
        n = len(out)
        prev = out[:]
        for i in range(1, n - 1):
            if prev[i] is None or prev[i - 1] is None or prev[i + 1] is None:
                continue
            if mask is not None and not (mask[i - 1] and mask[i] and mask[i + 1]):
                continue
            if not (_can_pair(i - 1, i) and _can_pair(i, i + 1)):
                continue
            mixed = {k: 0.25 * prev[i - 1][k] + 0.5 * prev[i][k] + 0.25 * prev[i + 1][k] for k in prev[i]}
            out[i] = dimensions.normalize_100(mixed)
    return out
