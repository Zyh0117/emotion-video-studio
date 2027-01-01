"""Compare an automatically generated emotion_data.json against a reference (hand-authored) one."""
from __future__ import annotations

import numpy as np

from studio.dimensions import DIM_IDS, DIM_MAP

_OK_TOP1, _OK_DRAMA = 0.6, 0.8   # thresholds from the plan
_POS_HIGH = {"hype", "delight"}
_NEG_HIGH = {"outburst", "angry"}


def _top(scores):
    return max(DIM_IDS, key=lambda k: scores.get(k, 0) or 0)


def _group(dim_id):
    return DIM_MAP[dim_id]["group"] if dim_id in DIM_MAP else ""


def _shifts(kfs):
    """Times where dominant emotion switches between consecutive active keyframes."""
    active = [k for k in kfs if not k.get("outro") and k.get("scores")]
    out = []
    for a, b in zip(active, active[1:]):
        ta, tb = _top(a["scores"]), _top(b["scores"])
        if ta != tb:
            out.append((float(b["t"]), tb))
    return out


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
    confusion = {}
    group_hits = 0
    swaps = 0
    for rk in r_kfs:
        if rk.get("outro"):
            continue
        ak = _scores_at(a_kfs, rk["t"], tol)
        rt = _top(rk["scores"])
        if ak is None:
            matches.append({"t": rk["t"], "ref_top": rt, "auto_top": None, "hit": False, "group_hit": False})
            continue
        at = _top(ak["scores"])
        hit = rt == at
        ghit = _group(rt) == _group(at)
        if ghit:
            group_hits += 1
        if not hit:
            confusion[(rt, at)] = confusion.get((rt, at), 0) + 1
            if (rt in _POS_HIGH and at in _NEG_HIGH) or (rt in _NEG_HIGH and at in _POS_HIGH):
                swaps += 1
        matches.append({"t": rk["t"], "ref_top": rt, "auto_top": at, "hit": hit, "group_hit": ghit,
                        "ref_drama": rk.get("drama"), "auto_drama": ak.get("drama"),
                        "ref_w": {k: v for k, v in rk["scores"].items() if v >= 15},
                        "auto_w": {k: v for k, v in ak["scores"].items() if v >= 15}})
    hits = sum(1 for m in matches if m["hit"])
    n_cmp = max(1, len(matches))
    top1 = hits / n_cmp
    group_acc = group_hits / n_cmp

    end = min(max(k["t"] for k in r_kfs), max(k["t"] for k in a_kfs) if a_kfs else 1) + 0.5
    ts = np.arange(0, end, 0.5)
    ra, aa = _interp(r_kfs, "drama", ts), _interp(a_kfs, "drama", ts)
    spearman = float(np.corrcoef(np.argsort(np.argsort(ra)), np.argsort(np.argsort(aa)))[0, 1]) if ra.std() > 0 and aa.std() > 0 else 0.0
    drama_mae = float(np.mean(np.abs(ra - aa)))
    rv, av = _interp(r_kfs, "valence", ts), _interp(a_kfs, "valence", ts)
    valence_mae = float(np.mean(np.abs(rv - av)))

    # Transition lag: for each ref emotion switch, find nearest auto switch within 2.5s
    r_shifts = _shifts(r_kfs)
    a_shifts = _shifts(a_kfs)
    lags = []
    for rt_s, _ in r_shifts:
        if not a_shifts:
            break
        best_d = min(abs(at_s - rt_s) for at_s, _ in a_shifts)
        if best_d <= 2.5:
            lags.append(best_d)
    avg_lag = round(float(np.mean(lags)), 2) if lags else None

    ref_ch = [c for c in ref.get("chapters", [])]
    auto_ch = [c for c in auto.get("chapters", [])]
    aligned = sum(1 for c in ref_ch if any(abs(c["t"] - a["t"]) <= 1.0 for a in auto_ch))
    chapter_align = aligned / max(1, len(ref_ch))

    top_conf = [
        {"ref": r, "auto": a, "count": cnt}
        for (r, a), cnt in sorted(confusion.items(), key=lambda kv: -kv[1])[:5]
    ]

    rep = {
        "ok": top1 >= _OK_TOP1 and spearman >= _OK_DRAMA,
        "top1_agreement": round(top1, 3), "top1_hits": hits, "compared": len(matches),
        "group_agreement": round(group_acc, 3), "group_hits": group_hits,
        "drama_spearman": round(spearman, 3), "drama_mae": round(drama_mae, 1),
        "valence_mae": round(valence_mae, 3),
        "hype_outburst_swaps": swaps,
        "shift_count_ref": len(r_shifts), "shift_count_auto": len(a_shifts), "avg_shift_lag_s": avg_lag,
        "confusion_pairs": top_conf,
        "chapter_alignment": round(chapter_align, 3), "ref_chapters": len(ref_ch), "auto_chapters": len(auto_ch),
        "auto_keyframes": len(a_kfs), "ref_keyframes": len([k for k in r_kfs if not k.get("outro")]),
        "matches": matches,
    }
    return rep


def print_report(rep, usage=None):
    print(f"主情绪一致率      {rep['top1_agreement']:.0%}  ({rep['top1_hits']}/{rep['compared']}，目标 ≥ {int(_OK_TOP1 * 100)}%)")
    print(f"6 大类一致率      {rep.get('group_agreement', 0):.0%}  ({rep.get('group_hits', 0)}/{rep['compared']})")
    print(f"drama 曲线相关    {rep['drama_spearman']:+.2f} (Spearman，目标 ≥ {_OK_DRAMA})  平均绝对差 {rep['drama_mae']}  效价 MAE {rep.get('valence_mae', 0):.2f}")
    lag = rep.get("avg_shift_lag_s")
    lag_txt = f"{lag:.2f}s" if lag is not None else "—"
    print(f"切换次数/延迟     参考 {rep.get('shift_count_ref', 0)} 次 / 自动 {rep.get('shift_count_auto', 0)} 次  对齐延迟 {lag_txt}")
    print(f"燃爆↔暴怒错位     {rep.get('hype_outburst_swaps', 0)} 次")
    print(f"章节时间对齐      {rep['chapter_alignment']:.0%}  (参考 {rep['ref_chapters']} 章 / 自动 {rep['auto_chapters']} 章)")
    print(f"关键帧            自动 {rep['auto_keyframes']} / 参考 {rep['ref_keyframes']}")
    if usage:
        print(f"API 用量          {usage.get('calls', 0)} 次 · {usage.get('prompt_tokens', 0)}+{usage.get('completion_tokens', 0)} tok · {usage.get('seconds', 0)}s")
    confs = rep.get("confusion_pairs") or []
    if confs:
        fmt = "、".join(
            f"{DIM_MAP[c['ref']]['label'] if c['ref'] in DIM_MAP else c['ref']}→"
            f"{DIM_MAP[c['auto']]['label'] if c['auto'] in DIM_MAP else c['auto']}×{c['count']}"
            for c in confs
        )
        print(f"高频混淆          {fmt}")
    print("\n时间     参考 → 自动")
    for m in rep["matches"]:
        mark = "✓" if m["hit"] else ("~" if m.get("group_hit") else "✗")
        rt = DIM_MAP[m["ref_top"]]["label"] if m["ref_top"] in DIM_MAP else m["ref_top"]
        at = DIM_MAP[m["auto_top"]]["label"] if m.get("auto_top") in DIM_MAP else "—"
        print(f"  {m['t']:6.2f}s  {mark} {rt} → {at}   drama {m.get('ref_drama')} → {m.get('auto_drama')}")
    print("\n结果：" + ("通过" if rep["ok"] else "未达标"))
