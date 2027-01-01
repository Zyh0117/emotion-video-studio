"""Prompts for the two LLM passes (global understanding, then one call per keyframe)."""
from __future__ import annotations

import json

from studio import config, dimensions
from studio.keyframes import content_len

FEWSHOT_TIMES = (27.1, 37.3)   # hand-authored keyframes of the demo video used as examples

GLOBAL_SYSTEM = (
    "你是一名短视频情绪分析师。你会拿到一段视频的语音转写（带时间戳）、镜头切分、总览拼图（如有）和基本信息，"
    "请输出对整条视频的理解结果，用于后续逐关键帧的情绪标注。只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。"
)

GLOBAL_USER = """【视频信息】时长 {duration:.1f} 秒；共 {n_shots} 个镜头：{shots}；切镜时刻：{cuts}；定格区间：{freezes}；片尾从 {outro:.1f} 秒开始（片尾无人物，不做情绪分析）。
【语音转写】（自动转写，可能有错别字或谐音错词；单位秒）
{transcript}
【音量】最响的几个时刻：{loud}；全片共 {n_segs} 句。
【输出 JSON 结构】
{{
 "title": "视频标题，≤20 字，准确概括内容和梗",
 "subtitle": "一句话说明这是什么内容（≤24 字）",
 "author": "作者/主播名（优先从画面水印提取），无法判断则填空字符串",
 "summary": "≤140 字：先明确场景与人物角色（例如是亲自操作游戏，还是二路解说/看比赛/看视频反应，还是对镜头口播）；再概括剧情脉络、核心梗/笑点/冲突点、情绪起伏",
 "chapters": [{{"t": 0.0, "label": "章节名≤6字", "tag": "一句话看点≤12字"}}],
 "stage_labels": {{"cut": "切镜时的徽标文案≤10字，点出前后反差", "freeze": "画面定格时的徽标文案≤10字", "outro": "片尾徽标文案≤10字"}}
}}
要求：chapters 给 5–12 个，按时间升序，第一个 t=0，时间都要在 0 到 {outro:.1f} 秒之间；遇到明显谐音错字（如把游戏术语/选手名转错），请结合画面字幕修正，不要把乱码直接写进标题或章节名。"""

KEYFRAME_SYSTEM = """你是短视频情绪分析师，负责给视频中【分析对象】在某一时刻的情绪做 {n_dims} 维占比标注，并写一句解说。

【{n_dims} 个情绪维度】（权重为整数，总和必须为 100）
{taxonomy}

【判断依据】按优先级：
{vision_block}
2. 台词：画面里若有烧录字幕，必须逐字以字幕为准修正自动转写错字；结合前后句理解反讽、玩梗或解说语境。
3. 线索：音量 z 值（>1 明显提高，>2 爆发）、语速、音高相对基线倍数、头部偏航（≈0 正脸，负值偏左，正值偏右，|值|>0.55 为侧脸）、人脸框面积变化（正=凑近镜头）、面部运动 z 值（越大动作越剧烈）以及相对全片关键帧的排名。

【规则】
- 必须先观察再打分：严格按 `quote` → `face` → `voice` → `buddy` → `weights` → `drama` → `comment` 的字段顺序输出，让情绪权重建立在你刚刚写下的表情与语气观察上。
- quote：逐字抄写该时刻所在句子的台词；若画面里有清晰字幕，必须以字幕文字为准（忽略错乱的自动转写）；无台词且无字幕填 "（无台词）"。
- face：{face_rule}
- voice：用 " · " 分隔的 3 个语气/节奏/音量短语（各 ≤10 字），结合台词与音量、音高、语速线索；无台词填 "无台词 · — · —"。
- buddy：画面里其他人的反应（≤20 字）；没有其他人（或只有背景/赛场小窗）填 "—"。
- weights：只写非零的 2–5 个维度（未写默认 0），非负整数，总和恰为 100，禁止全 0。**必须大胆拉开区分度，严禁机械套用固定比例（如 45/35/20、50/30/20）**：
  - 易混对判据：`hype`（燃爆）= 正向兴奋高吼/欢呼/爽炸，`outburst`（暴怒）= 负面破防怒骂/生气咆哮（严禁混用！）；`admire`（佩服）= 认可他人表现，`proud`（得意）= 自己稳赢/预测准的小暗爽，`delight`（惊喜）= 突如其来的好意外；`embarrassed`（尴尬）= 社死/摸鼻找补/笑中带窘，`helpless`（无奈）= 拿人没辙叹气，`speechless`（无语）= 彻底麻了；`relieved`（释然）= 紧绷后松一口气，`calm`（平静）= 始终平缓无波澜。
  - 明显笑/吐槽/玩梗大胆给 `amused`/`delight`/`hype` 55–80%；明显惊讶/看傻给 `shock` 50–80%；明显不满/嫌弃/破防给 `annoyed`/`disdain`/`angry`/`outburst` 50–80%；全神贯注盯操作给 `focused` 50–75%。
  - 只有画面真正毫无波澜、安静过渡时才让 `calm` 当主维度——**不要把轻笑、吐槽、看回放都默认归进 `calm`**。
  - 允许 `70/20/10`、`62/26/12`、`80/15/5` 等自然不规则整数；仅禁止毫无依据地填单一 `100%`。
- drama：0–100 整数，节目效果/戏剧张力，务必相对全片拉开层次：安静过渡/喝水 10–25，普通解说 30–50，明显笑点/吐槽/小反转 55–75，高能爆梗/连杀/大笑/震惊 80–95。
- comment：≤40 字中文解说，口语化、准确点出情绪和具体原因（例如看到什么画面/说了什么梗），像懂梗的弹幕解说；不要复述台词，不要瞎猜不存在的剧情，**避免多帧重复相同句式**。
- **反幻觉禁令**：
  1. 只写画面中真实看得见的细节，禁止套用「眼镜滑到鼻尖」「瞳孔地震」「眼神发亮」「眼角弯成月牙」等不存在或重复的模板词。
  2. 看清人物角色：如果人物只是在看比赛/看视频做解说（并非亲自操作），禁止写「仿佛下一秒就要开枪」「进入对枪状态」等错误描述。
  3. 若画面明显诡异、恐怖、惊悚或悲伤（暗冷光、血迹、哭泣），不要因人物嘴角上扬或无台词机械判为好笑/期待，请结合整体氛围判断（如恐惧/紧张/难过/错愕）。
- 只输出一个 JSON 对象，不要 Markdown 代码块，不要解释。

【输出 JSON 结构】（严格保持字段顺序：先观察，再打分；不要抄固定数字）
{{"quote": "...", "face": "...", "voice": "...", "buddy": "...", "weights": {{"<维度id>": <占比>, "<维度id>": <占比>}}, "drama": <0-100>, "comment": "..."}}
（可用维度 id 共 {n_dims} 个：{weight_ids}）
{fewshot}"""

KEYFRAME_USER = """【全局背景】《{title}》{summary}
【章节】{chapters}
【本时刻】t={t:.2f}s · 第 {shot} 镜头 · 章节「{chapter}」{prev}
【分析对象位置】人脸框中心 ({cx:.2f}, {cy:.2f})，宽高约占画面 {pw:.0%}×{ph:.0%}（归一化坐标，原点左上）
【自动转写台词（如有画面字幕请以字幕为准覆盖）】所在句 [{start:.2f}–{end:.2f}]：{text}
　上一句：{prev_line}
　下一句：{next_line}
【近 1.5 秒的词】{words}
【线索】音量 z={audio_z}（近 1 秒峰值 {peak}）；语速 {cps} 字/秒；头部偏航 {yaw}（1.5 秒内变化 {yaw_delta}）；人脸框面积 1.5 秒内变化 {scale}；面部运动 z={motion_z}；事件：{events}
【本地补充线索】{cues}
【图片】{image_note}"""

REPAIR = "上一次回复不是合法 JSON。请重新输出同一个 JSON 对象：只输出 JSON 本体，不要代码块，不要任何解释。"
REPAIR_WEIGHTS = "上一次回复的 weights 全为 0 或缺少有效维度 id，无法使用。请重新输出完整的 JSON 对象：weights 里至少包含 2 个正整数维度（可用维度见系统提示词），总和恰为 100，不要全填 0。"

CALIBRATE_SYSTEM = """你是短视频情绪标注总审校。你将看到同一条视频【全部关键帧】的初步标注汇总表（含时间戳、镜头、台词、面部观察、语气线索、本地声画指标、初步权重、drama 和解说）。

【职责】只对**明显有问题**的关键帧输出修正（没问题的不要列出来！）。重点检查 4 件事：
1. **极端或雷同权重**：若大量帧机械重复同一种比例（如反复出现 `45/35/20`、`50/30/20`），或把明显笑/吐槽/震惊压回 `calm`，或毫无依据填 `100%`，请按该帧实际观察拉开真实比例——**切勿把有情绪起伏的帧压平回 `calm`**。
2. **主情绪误判**：结合台词、上下文、声画指标（音量/音高/运动）和前后镜头，修正明显判反的帧（例如兴奋喊叫被判成惊呆/发懵、开心吐槽被判成紧张/愤怒、诡异恐怖被判成好笑）。
3. **drama 层次失衡**：横向对比全片，确保安静过渡 10–25、普通解说 30–50、笑点/吐槽/反转 55–75、真正高潮 80–95，不要整片挤在 25–40。
4. **模板套话重复**：若多帧 `comment` 或 `face` 反复抄同一句套话（如「仿佛下一秒就要开枪」「盯着画面看回放，表情松弛带点淡淡笑意」「眼镜滑到鼻尖」「瞳孔地震」），请结合该帧具体台词/线索改成自然且有区分度的中文短句（不要编造未观察到的细节）。

【输出 JSON 结构】只输出 JSON 对象，不要代码块或解释：
{{"updates": [{{"idx": 5, "weights": {{"<维度id>": <占比>, "<维度id>": <占比>}}, "drama": <0-100>, "comment": "..."}}]}}
要求：
- `idx` 必须是输入表里出现过的整数编号；无需修改的帧省略。
- 若提供 `weights`，用 2–5 个有效维度 id（{weight_ids}），非负整数，总和恰为 100。
- `drama` 为 0–100 整数；`comment` ≤40 字。
- 如果全部都很合理，输出 {{"updates": []}}。"""


def fewshot_examples():
    """Return None so models never anchor onto hard-coded numeric splits (e.g. 45/35/20) or canned wording."""
    return None


VISION_WITH_IMAGES = (
    "1. 画面：眉眼、嘴型、头部姿态、光线氛围、道具与烧录字幕（第 1 张图是合成面板：大画面为当前时刻 t，"
    "两张小图分别是前 0.3 秒与后 0.3 秒，均标注时间戳；第 2 张图是分析对象的人脸特写）。"
)
VISION_WITHOUT_IMAGES = ('1. 画面：本次没有图片（当前模型不支持看图），不要编造可见的表情细节；'
                         '依据台词、【本地补充线索】里的表情识别/韵律/语言线索判断，'
                         '头部偏航、运动量、音量的大幅变化可视作情绪突变的信号。')
FACE_RULE_WITH_IMAGES = '用 " · " 分隔的 3 个可见面部/身体线索（各 ≤8 字），只写特写图里真实看得出来的动作，避免重复套话。'
FACE_RULE_WITHOUT_IMAGES = ('以「无画面信息」开头，再用 " · " 接 2 条由线索（表情识别、偏航、人脸框变化、运动量）做的谨慎推断，各 ≤8 字。')


def cues_text(c):
    """The local cues of one keyframe as one readable block (expression, prosody, language, ranks)."""
    parts = []
    e = c.get("expr")
    if e:
        parts.append(f"表情识别（FER+ 本地模型，仅参考；说话张嘴易被判为「惊讶」）：{e['top']}，表情强度 {e['intensity']:.2f}（0=面无表情）")
    p = c.get("prosody")
    if p:
        bits = []
        if p.get("f0_ratio") is not None:
            bits.append(f"音高为本人基线的 {p['f0_ratio']:.2f} 倍（{p['f0_ratio'] - 1:+.0%}）")
        if p.get("f0_slope_hz_s") is not None:
            bits.append(f"句内音高斜率 {p['f0_slope_hz_s']:+.1f} Hz/s")
        if p.get("energy_slope_db_s") is not None:
            bits.append(f"音量斜率 {p['energy_slope_db_s']:+.1f} dB/s（正=越说越响）")
        if p.get("energy_range_db") is not None:
            bits.append(f"句内音量起伏 {p['energy_range_db']:.0f} dB")
        if p.get("pause_before_s") is not None:
            bits.append(f"句前停顿 {p['pause_before_s']:.1f}s")
        if p.get("pause_after_s") is not None:
            bits.append(f"句后停顿 {p['pause_after_s']:.1f}s")
        if p.get("rate_accel") is not None:
            bits.append(f"后半句语速 ×{p['rate_accel']:.2f}")
        if p.get("word_prob") is not None:
            bits.append(f"转写置信度 {p['word_prob']:.2f}" + (f"（可疑词：{'、'.join(p['low_conf_words'])}）" if p.get("low_conf_words") else ""))
        if bits:
            parts.append("韵律：" + "，".join(bits))
    if c.get("pitch_ratio") is not None:
        parts.append(f"此刻音高为基线的 {c['pitch_ratio']:.2f} 倍")
    if c.get("lang"):
        parts.append("语言线索：" + "、".join(c["lang"]))
    ranks = c.get("ranks") or {}
    if ranks:
        names = {"loudness": "音量", "motion": "运动", "expression": "表情", "pitch": "音高"}
        parts.append("相对全片关键帧：" + "、".join(f"{names.get(name, name)}第 {rk}/{n}" for name, (rk, n) in ranks.items()))
    return "；\n".join(parts) if parts else "无"


def omni_batch_system():
    return OMNI_BATCH_SYSTEM.format(
        n_dims=len(dimensions.DIMENSIONS),
        weight_ids=", ".join(dimensions.DIM_IDS),
        taxonomy=dimensions.taxonomy_text(),
    )


def omni_dual_batch_system():
    return OMNI_DUAL_BATCH_SYSTEM.format(
        n_dims=len(dimensions.DIMENSIONS),
        weight_ids=", ".join(dimensions.DIM_IDS),
        taxonomy=dimensions.taxonomy_text(),
    )


def omni_dual_batch_user(batch_kfs, t0, t1, has_audio=True):
    lines = []
    for pos, kf in enumerate(batch_kfs):
        c = kf.get("context") or {}
        seg = c.get("segment") or {}
        asr_txt = (seg.get("text") or "").strip()[:80]
        ev = "、".join(c.get("events") or []) or ""
        az = c.get("audio_z")
        az_txt = f" 音量z={az:.1f}" if az is not None else ""
        vis = f"A={'在画面' if kf.get('_box') else '暂离'}, B={'在画面' if kf.get('_box_b') else '暂离'}"
        lines.append(f"- 图{pos + 1} t={float(kf['t']):.2f}s（{vis}；{az_txt}；触发:{kf.get('why', 'peak')}{' ' + ev if ev else ''}）参考转写：{asr_txt or '（无）'}")
    ts_list = ", ".join(f"{float(kf['t']):.2f}" for kf in batch_kfs)
    audio_note = (
        f"已附 {t0:.1f}–{t1:.1f}s 真实原音频。请结合音色、停顿以及绿框 A / 蓝框 B 内的口型判断哪句话、哪个笑声属于哪个人物。"
        if has_audio else
        "本段无音轨，仅依据画面表情、绿框 A / 蓝框 B 和参考字幕判断。"
    )
    return (
        f"【时间窗】{t0:.1f}–{t1:.1f}s（共 {len(batch_kfs)} 张按顺序排列的关键帧图片，每帧绿框=A、蓝框=B，左上角标有 t=秒数）\n"
        f"【音频】{audio_note}\n"
        f"【关键帧清单】\n" + "\n".join(lines) + "\n"
        f"请严格按清单顺序覆盖全部 {len(batch_kfs)} 个时间点：{ts_list}，为每个时间点同时输出 `A` 和 `B` 两位人物的判断。"
    )


def omni_dual_global_user(faces, kfs, res_a, res_b, scenes, has_overview=False, rt_asr=None):
    content = content_len(faces)
    rows = []
    for kf, ra, rb in zip(kfs, res_a, res_b):
        t = round(float(kf["t"]), 2)
        parts = []
        if ra:
            qa = "" if ra.get("quote") == "（无台词）" else (ra.get("quote") or "")
            parts.append(f"A(d={ra.get('drama')}) {qa}｜{ra.get('comment') or ''}")
        if rb:
            qb = "" if rb.get("quote") == "（无台词）" else (rb.get("quote") or "")
            parts.append(f"B(d={rb.get('drama')}) {qb}｜{rb.get('comment') or ''}")
        if parts:
            rows.append(f"[{t:.1f}s] " + " || ".join(parts))
    scene_txt = "；".join(dict.fromkeys(s.strip() for s in (scenes or []) if s and s.strip()))[:300]
    rt_lines = []
    for item in (rt_asr or []):
        if not isinstance(item, dict):
            continue
        tr = str(item.get("transcript") or "").strip()
        em = str(item.get("emotion") or "").strip()
        if not tr and not em:
            continue
        emo_tag = f"（声学情绪：{em}）" if em else ""
        rt_lines.append(f"[{float(item.get('t0', 0.0)):.1f}–{float(item.get('t1', 0.0)):.1f}s]{emo_tag} {tr}")
    rt_block = ("\n【Realtime 内置原音频听写与声学情绪】\n" + "\n".join(rt_lines)[:1200] + "\n") if rt_lines else ""
    base = (
        f"【视频信息】双人分析 · 时长 {faces['duration']:.1f} 秒；共 {len(faces.get('shots') or [1])} 个镜头；"
        f"切镜时刻：{', '.join(f'{c:.2f}s' for c in faces['cuts']) or '无'}；"
        f"片尾从 {faces['outro_start']:.1f} 秒开始。\n"
        f"【各段真实场景观察】{scene_txt or '—'}\n"
        f"{rt_block}"
        f"【双人逐关键帧记录（A=绿框，B=蓝框）】\n"
        + ("\n".join(rows) or "（无）")
        + "\n\n【输出 JSON 结构】\n"
        "{\n"
        ' "title": "视频标题，≤20 字，概括两位人物的互动/反差与核心梗",\n'
        ' "subtitle": "一句话说明内容（≤24 字）",\n'
        ' "author": "作者/主播名（优先从总览图水印提取），无法判断填空字符串",\n'
        ' "summary": "≤140 字：概括人物 A 与人物 B 的身份关系、互动主线与情绪反差",\n'
        ' "chapters": [{"t": 0.0, "label": "章节名≤6字", "tag": "一句话看点≤12字"}],\n'
        ' "stage_labels": {"cut": "切镜转场徽标≤10字", "freeze": "定格徽标≤10字", "outro": "片尾徽标≤10字"}\n'
        "}\n"
        f"要求：chapters 给 6–12 个，按时间升序，第一个 t=0，都在 0 到 {content:.1f} 秒之间。"
    )
    if has_overview:
        base += "\n【总览图】已附全片总览拼图，请结合角落水印提取 author，并校对真实游戏/场景名称。"
    return base


def omni_batch_user(batch_kfs, t0, t1, has_audio=True):
    ts_list = [round(float(kf["t"]), 2) for kf in batch_kfs]
    lines = []
    for i, kf in enumerate(batch_kfs, start=1):
        c = kf.get("context") or {}
        seg = (c.get("segment") or {}).get("text") or ""
        hint = f"；参考切镜/事件：{'、'.join(c['events'])}" if c.get("events") else ""
        asr_hint = f"（参考转写，以实际听到的原音频和字幕为准：{seg[:36]}）" if seg else ""
        lines.append(f"  图{i}: t={float(kf['t']):.2f}s{hint}{asr_hint}")
    audio_note = (
        f"已附上 {t0:.1f}–{t1:.1f}s 的【真实原音频】（含真实笑声、叹气、喊叫、语速与背景音），请仔细听原声！"
        if has_audio else
        "本段无音轨，请仅依据画面与字幕判断。"
    )
    return (
        f"【本窗口】{t0:.1f}–{t1:.1f}s，共 {len(batch_kfs)} 张带左上角时间戳的关键帧。\n"
        f"【音频】{audio_note}\n"
        f"【关键帧清单】\n" + "\n".join(lines) + "\n"
        f"请严格按清单顺序覆盖全部 {len(batch_kfs)} 个时间点：{ts_list}，并横向对比本段情绪起伏。"
    )


def omni_global_user(faces, kfs, results, scenes, has_overview=False, rt_asr=None):
    content = content_len(faces)
    rows = []
    for kf, res in zip(kfs, results):
        if not res:
            continue
        t = round(float(kf["t"]), 2)
        q = res.get("quote") or ""
        c = res.get("comment") or ""
        d = res.get("drama")
        if q == "（无台词）":
            q = ""
        rows.append(f"[{t:.1f}s d={d}] {q}｜{c}")
    scene_txt = "；".join(dict.fromkeys(s.strip() for s in (scenes or []) if s and s.strip()))[:300]
    rt_lines = []
    for item in (rt_asr or []):
        if not isinstance(item, dict):
            continue
        tr = str(item.get("transcript") or "").strip()
        em = str(item.get("emotion") or "").strip()
        if not tr and not em:
            continue
        span = f"[{float(item.get('t0', 0.0)):.1f}–{float(item.get('t1', 0.0)):.1f}s]"
        emo_tag = f"（声学情绪：{em}）" if em else ""
        rt_lines.append(f"{span}{emo_tag} {tr}")
    rt_block = ("\n【Realtime 内置原音频听写与声学情绪】\n" + "\n".join(rt_lines)[:1500] + "\n") if rt_lines else ""
    base = (
        f"【视频信息】时长 {faces['duration']:.1f} 秒；共 {len(faces.get('shots') or [1])} 个镜头；"
        f"切镜时刻：{', '.join(f'{c:.2f}s' for c in faces['cuts']) or '无'}；"
        f"片尾从 {faces['outro_start']:.1f} 秒开始。\n"
        f"【各段真实场景观察】{scene_txt or '—'}\n"
        f"{rt_block}"
        f"【逐关键帧已确认原话与解说】（直接来自原音频听写+画面，准确度高于传统 ASR）\n"
        + ("\n".join(rows) or "（无）")
        + "\n\n【输出 JSON 结构】\n"
        "{\n"
        ' "title": "视频标题，≤20 字，准确点出真实游戏/主题和核心梗",\n'
        ' "subtitle": "一句话说明内容（≤24 字）",\n'
        ' "author": "作者/主播名（优先从总览图水印提取），无法判断填空字符串",\n'
        ' "summary": "≤140 字：明确人物是在看比赛二路解说还是亲自操作/口播，概括主线与情绪起伏",\n'
        ' "chapters": [{"t": 0.0, "label": "章节名≤6字", "tag": "一句话看点≤12字"}],\n'
        ' "stage_labels": {"cut": "切镜转场徽标≤10字", "freeze": "定格徽标≤10字", "outro": "片尾徽标≤10字"}\n'
        "}\n"
        f"要求：chapters 给 6–12 个，按时间升序，第一个 t=0，都在 0 到 {content:.1f} 秒之间，不要把无关内容或错字写进标题/章节。"
    )
    if has_overview:
        base += "\n【总览图】已附全片总览拼图，请结合角落水印提取 author，并校对真实游戏/场景名称。"
    return base


OMNI_DUAL_BATCH_SYSTEM = """你是短视频双人多模态情绪分析师。你同时拿到一段【真实原音频】和若干张【带时间戳及绿/蓝方框的关键帧图片】。
- **绿色方框（角标 A）= 人物 A**
- **蓝色方框（角标 B）= 人物 B**

【{n_dims} 个情绪维度】（每位人物各自输出整数权重，总和必须为 100）
{taxonomy}

【核心准则】
1. **严格分离 A 与 B**：绝不把 A 的台词、笑声或表情错安到 B 头上（反之亦然）！判断说话人时优先结合原音色、停顿和绿框 A / 蓝框 B 内的口型；若某人在画面中暂离（清单标注「暂离」），则只根据声音或上下文反应合理判断，无台词填 `"（无台词）"`。
2. **先观察再打分**：每人内部严格按 `quote` → `face` → `voice` → `weights` → `drama` → `comment` 顺序输出；`face` 只写该框内真实可见的表情动作，`voice` 只写原音频真实听到的语气。
3. **情绪区分清晰**：`hype`（燃爆）= 正向兴奋狂吼/欢呼，`outburst`（暴怒）= 负面破防怒骂；`admire`（佩服）= 认可他人，`proud`（得意）= 自己稳赢暗爽；`embarrassed`（尴尬）/ `helpless`（无奈）/ `speechless`（无语）按真实程度分开。**A 与 B 的反差正是双人视频核心看点，请如实各自独立打分，不要机械复制同一组权重。**
4. `weights` 只列非零的 2–4 个维度（总和恰为 100）；`drama` 范围 0–100；`comment` ≤30 字口语解说。
5. 只输出一个 JSON 对象，不要 Markdown 代码块或任何解释。

【输出 JSON 结构】
{{"scene": "一句话准确说明画面和 A/B 互动关系", "items": [{{"t": 0.0, "A": {{"quote": "...", "face": "...", "voice": "...", "weights": {{"<维度id>": <占比>}}, "drama": <0-100>, "comment": "..."}}, "B": {{"quote": "...", "face": "...", "voice": "...", "weights": {{"<维度id>": <占比>}}, "drama": <0-100>, "comment": "..."}}}}]}}
（可用维度 id 共 {n_dims} 个：{weight_ids}）"""


OMNI_BATCH_SYSTEM = """你是短视频多模态情绪分析师。你同时拿到一段【真实原音频】和同一时间窗内若干张【带时间戳的关键帧图片】。

【{n_dims} 个情绪维度】（整数权重，总和必须为 100）
{taxonomy}

【核心准则】
1. **原音频 + 画面优先**：`quote` 必须以你亲耳听到的原声和画面字幕为准（彻底无视错误的参考转写）。无说话时填 "（无台词）"。
2. **听出真实语气**：`voice` 写原音频里真实听到的声音状态（如「轻快笑声」「憋笑叹气」「拔高喊叫」「平稳叙述」「只有游戏音效」），**严禁夸张成声嘶力竭咆哮（除非真的在吼）或凭空编造声音**。
3. **只写看得见的表情**：`face` 只描述该时刻图里真实可见的表情和动作；严禁套用「眼镜滑落/瞳孔地震/捂嘴笑/点赞」等画面里不存在的动作。
4. **锁定目标与角色**：若画面中有绿色方框，**只分析绿框内的目标人物**，分屏/连麦里的其他人笑声、表情或插话不要算到目标人物头上；并分清其是「看比赛录像/二路解说」还是「亲自操作游戏」还是「对镜头口播」。
5. **情绪要敢于拉开、准确切换**：
   - 严格按 `t` → `quote` → `face` → `voice` → `buddy` → `weights` → `drama` → `comment` 顺序输出（先观察听到的和看到的，再打分）。
   - 横向对比本窗口内每一帧的真实强弱，易混对务必分清：**`hype`（燃爆）= 正向兴奋狂吼/欢呼/爽炸（如「上朝！」「Let's go!」「牛逼！」），`outburst`（暴怒）= 负面破防怒骂/生气咆哮（严禁混用！）**；`admire`（佩服）= 认可他人表现，`proud`（得意）= 自己稳赢/预测准的小暗爽，`delight`（惊喜）= 突如其来的好意外；`embarrassed`（尴尬）= 社死/摸鼻找补/笑中带窘，`helpless`（无奈）= 叹气没辙，`speechless`（无语）= 彻底麻了；`relieved`（释然）= 紧绷后松一口气，`calm`（平静）= 始终平缓无波动；`moved`（感动）= 温暖共情动容。
   - 平静看屏/回放过渡以 `calm`/`focused` 为主（不要误判为难过/烦躁/紧张），笑出声给 `amused`/`delight`/`hype` 55–85%，突然惊呼给 `shock`/`hype`/`delight` 55–85%，负面怒骂给 `outburst`/`angry` 55–85%，吐槽嫌弃给 `annoyed`/`disdain`/`helpless`/`embarrassed` 50–80%。
   - `weights` 只列非零的 2–4 个维度（总和恰为 100），避免每帧机械复制同一组数字。
   - `drama`（0–100）：安静过渡 10–25，正常解说 30–50，吐槽/笑点/小反差 55–75，高潮爆梗/大笑/震惊 80–95。
   - `comment`：≤35 字口语解说，点出情绪和具体原因，每帧尽量有区分度。
   - 只输出一个 JSON 对象，不要 Markdown 代码块或任何解释。

【输出 JSON 结构】
{{"scene": "一句话准确说明该段人物在干什么（含真实游戏/主题名）", "items": [{{"t": 0.0, "quote": "...", "face": "...", "voice": "...", "buddy": "—", "weights": {{"<维度id>": <占比>, "<维度id>": <占比>}}, "drama": <0-100>, "comment": "..."}}]}}
（可用维度 id 共 {n_dims} 个：{weight_ids}）"""


def keyframe_system(has_images=True):
    ex = fewshot_examples()
    fewshot = ""
    if ex:
        fewshot = "\n【校准范例】（展示轻反应 vs 高能反应的比例层次与先观察后打分的字段顺序）\n" + "\n".join(json.dumps(e, ensure_ascii=False) for e in ex)
    weight_ids = ", ".join(dimensions.DIM_IDS)
    return KEYFRAME_SYSTEM.format(
        n_dims=len(dimensions.DIMENSIONS), weight_ids=weight_ids,
        taxonomy=dimensions.taxonomy_text(), fewshot=fewshot,
        vision_block=VISION_WITH_IMAGES if has_images else VISION_WITHOUT_IMAGES,
        face_rule=FACE_RULE_WITH_IMAGES if has_images else FACE_RULE_WITHOUT_IMAGES,
    )


def calibrate_system():
    return CALIBRATE_SYSTEM.format(weight_ids=", ".join(dimensions.DIM_IDS))


def calibrate_user(kfs, results, global_info):
    rows = []
    for i, (kf, res) in enumerate(zip(kfs, results)):
        if not res or not res.get("scores"):
            continue
        c = kf.get("context") or {}
        top = {k: v for k, v in sorted(res["scores"].items(), key=lambda kv: -kv[1])[:4] if v > 0}
        e = c.get("expr") or {}
        p = c.get("prosody") or {}
        rows.append({
            "idx": i,
            "t": round(float(kf["t"]), 2),
            "shot": int(c.get("shot", 0)) + 1,
            "quote": res.get("quote") or "",
            "face": res.get("face") or "",
            "voice": res.get("voice") or "",
            "expr": e.get("top") or "",
            "audio_z": c.get("audio_z"),
            "motion_z": c.get("motion_z"),
            "f0_ratio": p.get("f0_ratio"),
            "weights": top,
            "drama": res.get("drama"),
            "comment": res.get("comment") or "",
        })
    return (
        f"【全片背景】《{global_info.get('title', '')}》{global_info.get('summary', '')}\n"
        f"【全部关键帧初标】（共 {len(rows)} 帧）\n"
        + json.dumps(rows, ensure_ascii=False)
    )


def _fmt_shots(faces):
    return "；".join(f"镜头{i + 1} {s['start']:.1f}–{s['end']:.1f}s" for i, s in enumerate(faces.get("shots") or []))


def global_user(faces, asr, has_overview=False):
    content = content_len(faces)
    segs = [s for s in (asr.get("segments") or []) if s["start"] < content]
    transcript = "\n".join(f"[{s['start']:.2f}-{s['end']:.2f}] {s['text']}" for s in segs) or "（无台词）"
    energy = asr.get("energy") or []
    loud = sorted(energy, key=lambda c: -c[1])[:5]
    base = GLOBAL_USER.format(
        duration=faces["duration"], n_shots=len(faces.get("shots") or [1]), shots=_fmt_shots(faces),
        cuts=", ".join(f"{c:.2f}s" for c in faces["cuts"]) or "无",
        freezes=", ".join(f"{a:.1f}–{b:.1f}s" for a, b in faces.get("freeze_runs", [])) or "无",
        outro=faces["outro_start"], transcript=transcript,
        loud=", ".join(f"{t:.1f}s" for t, _ in sorted(loud)) or "—", n_segs=len(segs),
    )
    if has_overview:
        base += "\n【总览图】已附上全片关键帧拼图。请以画面实际内容、光线氛围、道具、字幕和角落水印（用于提取 author）为准；若自动转写明显错乱或与画面不符，请忽略转写错误。"
    return base


def _chapter_at(global_info, t):
    label = ""
    for ch in global_info.get("chapters", []):
        if ch["t"] <= t + 0.05:
            label = ch["label"]
    return label or "—"


def keyframe_user(kf, global_info, has_images=True, prev=None):
    c = kf["context"]
    seg = c.get("segment") or {}
    st = kf.get("_box")
    words = " ".join(f"{w['word']}({w['start']:.2f})" for w in c.get("words_near", [])[:14]) or "—"
    def f(v, fmt="{:+.0%}", none="—"):
        return none if v is None else fmt.format(v)
    if has_images:
        n_panel = 1 if (kf.get("frames") or []) else 0
        n_images = n_panel + (1 if kf.get("face_crop") else 0)
        if n_panel:
            images_note = "共 {} 张：第 1 张为高清合成面板（大图为当前时刻 t，小图为前后 0.3 秒）{}。若画面有字幕，必须逐字读字幕覆盖自动转写。".format(
                n_images, "，第 2 张为分析对象人脸特写" if kf.get("face_crop") else ""
            )
        else:
            images_note = "共 0 张"
    else:
        images_note = "无（当前模型不支持图片输入，请依据台词与本地补充线索判断）。"
    if prev and prev.get("top"):
        prev_block = f"\n【上一时刻（{prev['t']:.2f}s）的判定】{prev['top']}；drama {prev.get('drama', '—')}；解说：{prev.get('comment', '')}\n（同一镜头内保持连贯，除非线索显示突变）"
    else:
        prev_block = ""
    chapters = " → ".join(f"{ch['t']:.1f}s {ch['label']}" for ch in global_info.get("chapters", []))
    return KEYFRAME_USER.format(
        title=global_info.get("title", ""), summary=global_info.get("summary", ""), chapters=chapters,
        t=c["t"], shot=c["shot"] + 1, chapter=_chapter_at(global_info, c["t"]), prev=prev_block,
        cx=st[0] + st[2] / 2 if st else 0.5, cy=st[1] + st[3] / 2 if st else 0.5,
        pw=st[2] if st else 0, ph=st[3] if st else 0,
        start=seg.get("start", 0), end=seg.get("end", 0), text=seg.get("text", "（无台词）"),
        prev_line=c.get("prev_line") or "—", next_line=c.get("next_line") or "—", words=words,
        audio_z=f(c.get("audio_z"), "{:.2f}"), peak=f(c.get("audio_z_peak_1s"), "{:.2f}"),
        cps=f(c.get("speech_rate_cps"), "{:.1f}"), yaw=f(c.get("yaw"), "{:.2f}"), yaw_delta=f(c.get("yaw_delta_1p5s"), "{:.2f}"),
        scale=f(c.get("box_scale_delta_1p5s")), motion_z=f(c.get("motion_z"), "{:.2f}"),
        events="、".join(c.get("events") or []) or "无",
        cues=cues_text(c),
        image_note=images_note,
    )
