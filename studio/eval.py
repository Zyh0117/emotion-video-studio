"""Compare an automatically generated emotion_data.json against a reference (hand-authored) one."""
from __future__ import annotations

import numpy as np

from studio.dimensions import DIM_IDS, DIM_MAP

_OK_TOP1, _OK_DRAMA = 0.6, 0.8   # thresholds from the plan


def _top(scores):
    return max(DIM_IDS, key=lambda k: scores.get(k, 0) or 0)


def _interp(kfs, key, ts):
    pts = [(k["t"], k[key]) for k in kfs if not k.get("outro")]
    if not pts:
        return np.zeros(len(ts))
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts], dtype=float)
    return np.interp(ts, xs, ys)


def _scores_at(kfs, t, tol):
    """Nearest keyframe within tol seconds, or None."""
    best, bd = None, 1e9
    for k in kfs:
        if k.get("outro"):
            continue
        d = abs(k["t"] - t)
        if d < bd:
            best, bd = k, d
    return best if bd <= tol else None


def compare(auto, ref, tol=1.2):
    a_kfs, r_kfs = auto.get("keyframes", []), ref.get("keyframes", [])
    matches = []
    for rk in r_kfs:
        if rk.get("outro"):
            continue
        ak = _scores_at(a_kfs, rk["t"], tol)
        if ak is None:
            matches.append({"t": rk["t"], "ref_top": _top(rk["scores"]), "auto_top": None, "hit": False})
            continue
        rt, at = _top(rk["scores"]), _top(ak["scores"])
        matches.append({"t": rk["t"], "ref_top": rt, "auto_top": at, "hit": rt == at,
                        "ref_drama": rk.get("drama"), "auto_drama": ak.get("drama"),
                        "ref_w": {k: v for k, v in rk["scores"].items() if v >= 15},
                        "auto_w": {k: v for k, v in ak["scores"].items() if v >= 15}})
    hits = sum(1 for m in matches if m["hit"])
    top1 = hits / max(1, len(matches))

    end = min(max(k["t"] for k in r_kfs), max(k["t"] for k in a_kfs) if a_kfs else 1) + 0.5
    ts = np.arange(0, end, 0.5)
    ra, aa = _interp(r_kfs, "drama", ts), _interp(a_kfs, "drama", ts)
    spearman = float(np.corrcoef(np.argsort(np.argsort(ra)), np.argsort(np.argsort(aa)))[0, 1]) if ra.std() > 0 and aa.std() > 0 else 0.0
    drama_mae = float(np.mean(np.abs(ra - aa)))

    ref_ch = [c for c in ref.get("chapters", [])]
    auto_ch = [c for c in auto.get("chapters", [])]
    aligned = sum(1 for c in ref_ch if any(abs(c["t"] - a["t"]) <= 1.0 for a in auto_ch))
    chapter_align = aligned / max(1, len(ref_ch))

    rep = {
        "ok": top1 >= _OK_TOP1 and spearman >= _OK_DRAMA,
        "top1_agreement": round(top1, 3), "top1_hits": hits, "compared": len(matches),
        "drama_spearman": round(spearman, 3), "drama_mae": round(drama_mae, 1),
        "chapter_alignment": round(chapter_align, 3), "ref_chapters": len(ref_ch), "auto_chapters": len(auto_ch),
        "auto_keyframes": len(a_kfs), "ref_keyframes": len([k for k in r_kfs if not k.get("outro")]),
        "matches": matches,
    }
    return rep


def print_report(rep):
    print(f"主情绪一致率      {rep['top1_agreement']:.0%}  ({rep['top1_hits']}/{rep['compared']}，目标 ≥ {int(_OK_TOP1 * 100)}%)")
    print(f"drama 曲线相关    {rep['drama_spearman']:+.2f} (Spearman，目标 ≥ {_OK_DRAMA})  平均绝对差 {rep['drama_mae']}")
    print(f"章节时间对齐      {rep['chapter_alignment']:.0%}  (参考 {rep['ref_chapters']} 章 / 自动 {rep['auto_chapters']} 章)")
    print(f"关键帧            自动 {rep['auto_keyframes']} / 参考 {rep['ref_keyframes']}")
    print("\n时间     参考 → 自动")
    for m in rep["matches"]:
        mark = "✓" if m["hit"] else "✗"
        rt = DIM_MAP[m["ref_top"]]["label"] if m["ref_top"] in DIM_MAP else m["ref_top"]
        at = DIM_MAP[m["auto_top"]]["label"] if m.get("auto_top") in DIM_MAP else "—"
        print(f"  {m['t']:6.2f}s  {mark} {rt} → {at}   drama {m.get('ref_drama')} → {m.get('auto_drama')}")
    print("\n结果：" + ("通过" if rep["ok"] else "未达标"))
