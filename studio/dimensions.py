"""Emotion taxonomy: the single source of truth for dimensions, groups and anchors.

Both the LLM prompts and the rendered deck read from here, so a change to a
label or an anchor propagates everywhere.
"""

DIMENSIONS = [
    {"id": "outburst",    "label": "暴怒", "en": "Outburst",    "group": "angry",    "color": "#FF2E63", "valence": -0.84, "arousal": 0.96, "desc": "负面破防怒吼、生气咆哮、情绪失控炸裂（不含兴奋欢呼）"},
    {"id": "angry",       "label": "恼火", "en": "Angry",       "group": "angry",    "color": "#EF4444", "valence": -0.82, "arousal": 0.78, "desc": "明显不爽、皱眉抱怨、带情绪输出"},
    {"id": "annoyed",     "label": "烦躁", "en": "Annoyed",     "group": "angry",    "color": "#F97316", "valence": -0.58, "arousal": 0.62, "desc": "不耐烦、越看越膈应、语速偏快"},
    {"id": "fear",        "label": "恐惧", "en": "Fear",        "group": "tense",    "color": "#D946EF", "valence": -0.84, "arousal": 0.88, "desc": "害怕慌张、心里发毛、躲闪僵硬"},
    {"id": "tense",       "label": "紧张", "en": "Tense",       "group": "tense",    "color": "#FACC15", "valence": -0.35, "arousal": 0.72, "desc": "紧绷压迫、提心吊胆、屏息等待"},
    {"id": "embarrassed", "label": "尴尬", "en": "Embarrassed", "group": "tense",    "color": "#FBBF24", "valence": -0.42, "arousal": 0.58, "desc": "社死窘迫、摸鼻捂脸找补、笑中带窘"},
    {"id": "skeptical",   "label": "质疑", "en": "Skeptical",   "group": "tense",    "color": "#F59E0B", "valence": -0.30, "arousal": 0.56, "desc": "眼神怀疑、连环反问、拒绝接受解释"},
    {"id": "disdain",     "label": "嫌弃", "en": "Disdain",     "group": "helpless", "color": "#C084FC", "valence": -0.60, "arousal": 0.42, "desc": "皱鼻撇嘴、一脸看不上、直接差评"},
    {"id": "sad",         "label": "难过", "en": "Sad",         "group": "helpless", "color": "#6366F1", "valence": -0.76, "arousal": 0.22, "desc": "失落委屈、沮丧低沉、语气发闷"},
    {"id": "helpless",    "label": "无奈", "en": "Helpless",    "group": "helpless", "color": "#8B5CF6", "valence": -0.42, "arousal": 0.34, "desc": "拿对方没辙、叹气哭笑不得、求公道"},
    {"id": "speechless",  "label": "无语", "en": "Speechless",  "group": "helpless", "color": "#818CF8", "valence": -0.46, "arousal": 0.25, "desc": "仰头闭眼、大脑宕机、彻底麻了"},
    {"id": "hype",        "label": "燃爆", "en": "Hype",        "group": "shock",    "color": "#00E5A0", "valence":  0.85, "arousal": 0.96, "desc": "正向兴奋狂吼、高潮炸场、爽到起飞"},
    {"id": "shock",       "label": "错愕", "en": "Shock",       "group": "shock",    "color": "#F472B6", "valence": -0.18, "arousal": 0.84, "desc": "意外发懵、吓一跳、剧本没这么写"},
    {"id": "delight",     "label": "惊喜", "en": "Delight",     "group": "shock",    "color": "#A3E635", "valence":  0.82, "arousal": 0.88, "desc": "又惊又喜、眼前一亮、喜出望外"},
    {"id": "focused",     "label": "认真", "en": "Focused",     "group": "calm",     "color": "#38BDF8", "valence":  0.08, "arousal": 0.38, "desc": "专注投入、一本正经分析拆解"},
    {"id": "calm",        "label": "平静", "en": "Calm",        "group": "calm",     "color": "#60A5FA", "valence":  0.05, "arousal": 0.14, "desc": "情绪平稳、动作衔接、语气平缓"},
    {"id": "relieved",    "label": "释然", "en": "Relieved",    "group": "calm",     "color": "#93C5FD", "valence":  0.42, "arousal": 0.24, "desc": "松一口气、总算稳了、尘埃落定"},
    {"id": "expectant",   "label": "期待", "en": "Expectant",   "group": "happy",    "color": "#2DD4BF", "valence":  0.52, "arousal": 0.48, "desc": "满怀盼头、好奇等待、准备迎接"},
    {"id": "admire",      "label": "佩服", "en": "Admire",      "group": "happy",    "color": "#10B981", "valence":  0.78, "arousal": 0.66, "desc": "真心赞叹、服气认可、被操作或观点折服"},
    {"id": "proud",       "label": "得意", "en": "Proud",       "group": "happy",    "color": "#6EE7B7", "valence":  0.74, "arousal": 0.68, "desc": "暗爽自豪、稳拿优势、小嚣张"},
    {"id": "moved",       "label": "感动", "en": "Moved",       "group": "happy",    "color": "#FDA4AF", "valence":  0.70, "arousal": 0.52, "desc": "温暖戳心、共情动容、眼眶发热"},
    {"id": "amused",      "label": "好笑", "en": "Amused",      "group": "happy",    "color": "#4ADE80", "valence":  0.68, "arousal": 0.62, "desc": "乐了逗笑、调侃幽默、喜剧反差感"},
]

GROUPS = [
    {"id": "angry",    "label": "恼火", "color": "#EF4444"},
    {"id": "helpless", "label": "无奈", "color": "#8B5CF6"},
    {"id": "tense",    "label": "紧张", "color": "#FACC15"},
    {"id": "shock",    "label": "惊讶", "color": "#F472B6"},
    {"id": "calm",     "label": "平静", "color": "#60A5FA"},
    {"id": "happy",    "label": "愉快", "color": "#4ADE80"},
]

# Group names always come from GROUPS so the two tables can never disagree.
_GROUP_LABEL = {g["id"]: g["label"] for g in GROUPS}
for _d in DIMENSIONS:
    _d["groupLabel"] = _GROUP_LABEL[_d["group"]]

DIM_IDS = [d["id"] for d in DIMENSIONS]
DIM_MAP = {d["id"]: d for d in DIMENSIONS}
GROUP_IDS = [g["id"] for g in GROUPS]

# Chinese label / English name -> id, so LLM output keyed by label still maps.
ALIASES = {"玩味": "amused", "爆发": "outburst", "兴奋": "hype", "狂喜": "hype", "赞叹": "admire"}
for _d in DIMENSIONS:
    ALIASES[_d["id"]] = _d["id"]
    ALIASES[_d["label"]] = _d["id"]
    ALIASES[_d["en"].lower()] = _d["id"]


def normalize_100(weights, dim_ids=None):
    """Scale non-negative weights to integers that sum to exactly 100.

    All-zero input falls back to 100% calm instead of raising, because LLM output
    must never crash the pipeline.
    """
    ids = dim_ids or DIM_IDS
    full = {k: max(0.0, float(weights.get(k, 0.0) or 0.0)) for k in ids}
    total = sum(full.values())
    if total <= 0:
        full["calm" if "calm" in ids else ids[0]] = 1.0
        total = 1.0
    scaled = {k: full[k] / total * 100.0 for k in ids}
    ints = {k: int(v) for k, v in scaled.items()}
    remainder = 100 - sum(ints.values())
    order = sorted(ids, key=lambda k: scaled[k] - ints[k], reverse=True)
    for k in order[:remainder]:
        ints[k] += 1
    assert sum(ints.values()) == 100
    return ints


def derive_va(scores):
    """Weighted valence / arousal from the dimension anchors."""
    val = sum((scores.get(d["id"], 0) / 100.0) * d["valence"] for d in DIMENSIONS)
    aro = sum((scores.get(d["id"], 0) / 100.0) * d["arousal"] for d in DIMENSIONS)
    return round(val, 3), round(aro, 3)


def taxonomy_text():
    """The 12 dimensions as a compact table for prompts."""
    lines = []
    for d in DIMENSIONS:
        lines.append(
            f"{d['id']}（{d['label']}，组：{d['groupLabel']}）：{d['desc']}。"
            f"效价锚点 {d['valence']:+.2f}，唤醒锚点 {d['arousal']:.2f}"
        )
    return "\n".join(lines)
