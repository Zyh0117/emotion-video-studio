"""Local cues that stand in for eyes when the LLM cannot see images.

* facial expression recognition (FER+ ONNX via OpenCV DNN) on the subject's face,
* speech prosody (pitch relative to the speaker's baseline, pitch slope, energy slope,
  pauses around an utterance, rate acceleration, transcript confidence),
* linguistic tags of the line being spoken,
* ranks of each keyframe against the others (loudest / most motion / most expressive).
All cheap, all CPU, no extra dependencies beyond OpenCV and NumPy.
"""
from __future__ import annotations

import re
import threading

import cv2
import numpy as np

from studio import assets, probe

EXPR_LABELS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
EXPR_ZH = {"neutral": "中性", "happiness": "高兴", "surprise": "惊讶", "sadness": "悲伤", "anger": "愤怒",
           "disgust": "厌恶", "fear": "恐惧", "contempt": "轻蔑"}

# ------------------------------------------------------------------------- expression
class ExpressionRecognizer:
    def __init__(self, model_path):
        self._lock = threading.Lock()
        self._ort = None
        self.net = None
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            self._ort = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
            self._ort_in = self._ort.get_inputs()[0].name
        except Exception:  # noqa: BLE001 - fallback to OpenCV DNN
            self.net = cv2.dnn.readNetFromONNX(str(model_path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def predict(self, frame, box):
        """8 class probabilities for a normalised [x, y, w, h] face box, or None."""
        H, W = frame.shape[:2]
        cx, cy = (box[0] + box[2] / 2) * W, (box[1] + box[3] / 2) * H
        w, h = max(16, int(box[2] * W * 0.86)), max(16, int(box[3] * H * 0.86))
        x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        crop = frame[y0:y0 + h, x0:x0 + w]
        if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        # FER+ expects raw 0-255 grayscale and subtracts its own mean in the first layer.
        if self._ort is not None:
            inp = gray.astype(np.float32).reshape(1, 1, 64, 64)
            out = np.asarray(self._ort.run(None, {self._ort_in: inp})[0]).reshape(-1)
        else:
            blob = cv2.dnn.blobFromImage(gray.astype(np.float32), scalefactor=1.0, size=(64, 64))
            with self._lock:
                self.net.setInput(blob)
                out = np.asarray(self.net.forward()).reshape(-1)
        if out.size != len(EXPR_LABELS):
            return None
        if out.min() < 0 or abs(out.sum() - 1.0) > 0.05:  # logits rather than softmax
            out = np.exp(out - out.max())
            out = out / out.sum()
        return out


_REC = None   # the FER+ net is ~35 MB on disk: load it once per process
_REC_LOCK = threading.Lock()


def load_expression_model():
    global _REC
    if _REC is None:
        with _REC_LOCK:
            if _REC is None:
                try:
                    _REC = ExpressionRecognizer(assets.ensure_model(assets.FERPLUS))
                except Exception:  # noqa: BLE001 - optional feature: cues simply stay absent
                    return None
    return _REC


def expression_pass(video_path, track, meta, hz=5.0, progress=None, should_stop=None):
    """Run FER+ on the subject at ~hz over the whole video. Returns [[t, [8 probs]], ...]."""
    rec = load_expression_model()
    if rec is None:
        return []
    from studio.keyframes import sample_track  # late import: module pair

    step = max(1, int(round(meta["fps"] / hz)))
    out = []
    n = meta["n_frames"]
    for idx, frame in probe.iter_frames(video_path, step):
        if should_stop and should_stop():
            return None
        t = idx / meta["fps"]
        st = sample_track(track, t)
        if st is None:
            continue
        try:
            p = rec.predict(frame, st[0])
        except Exception:  # noqa: BLE001
            p = None
        if p is not None:
            out.append([round(t, 3), [round(float(v), 3) for v in p]])
        if progress and idx % (step * 100) == 0:
            progress("keyframes", idx / max(1, n), f"本地表情识别 {t:5.1f}s / {meta['duration']:.1f}s")
    return out


def expression_at(series, t, window=0.4):
    """Mean expression probabilities within +-window seconds, or None."""
    if not series:
        return None
    rows = [p for tt, p in series if abs(tt - t) <= window]
    if not rows:
        return None
    return np.mean(np.array(rows), axis=0)


def expression_summary(probs):
    if probs is None:
        return None
    order = np.argsort(-probs)
    top = " · ".join(f"{EXPR_ZH[EXPR_LABELS[i]]} {probs[i] * 100:.0f}%" for i in order[:3])
    return {"top": top, "intensity": round(float(1.0 - probs[0]), 3),
            "probs": {EXPR_LABELS[i]: int(round(probs[i] * 100)) for i in range(len(EXPR_LABELS))}}


# ------------------------------------------------------------------------- prosody
def f0_series(audio, sr=16000, frame=0.04, hop=0.01, fmin=70.0, fmax=400.0):
    """Voiced-frame pitch track [[t, f0_hz], ...] by autocorrelation (NumPy only)."""
    n, h = int(sr * frame), int(sr * hop)
    if audio is None or len(audio) < n:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(audio, n)[::h].astype(np.float64)
    rms = np.sqrt((frames ** 2).mean(axis=1))
    if rms.max() <= 1e-6:
        return []
    spec = np.fft.rfft(frames * np.hanning(n), n=2 * n, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), axis=1)[:, :n]
    ac = ac / np.maximum(ac[:, :1], 1e-12)
    lo, hi = int(sr / fmax), int(sr / fmin)
    seg = ac[:, lo:hi + 1]
    lag = seg.argmax(axis=1) + lo
    peak = seg.max(axis=1)
    voiced = (rms > 0.35 * np.median(rms[rms > 1e-4]) if (rms > 1e-4).any() else rms > 0) & (peak > 0.5)
    f0 = np.where(voiced, sr / np.maximum(lag, 1), 0.0)
    t = (np.arange(len(f0)) * h + n / 2) / sr
    return [[round(float(ti), 3), round(float(fi), 1)] for ti, fi in zip(t, f0) if fi > 0]


def baseline_f0(f0, segments=None):
    """Median voiced pitch, preferring speech segments so BGM/SFX never skew the baseline."""
    if segments:
        speech_vals = [f for t, f in f0 if any(s["start"] <= t <= s["end"] for s in segments)]
        if len(speech_vals) >= 20:
            raw = float(np.median(speech_vals))
            # Reject extreme octave-halving / harmonic spikes from game audio or laughter bursts.
            trimmed = [f for f in speech_vals if 0.5 * raw <= f <= 1.8 * raw]
            return float(np.median(trimmed)) if trimmed else raw
    vals = [f for _, f in f0]
    return float(np.median(vals)) if vals else None


def _lookup(pairs):
    if not pairs:
        return lambda t: None
    ts = np.array([p[0] for p in pairs]); vs = np.array([p[1] for p in pairs], dtype=float)
    return lambda t: float(np.interp(t, ts, vs)) if ts[0] <= t <= ts[-1] else None


def segment_prosody(seg, energy, f0, baseline, prev_end=None, next_start=None, duration=0.0):
    """Prosody of one utterance. Everything is relative so it survives any speaker/mic."""
    out = {}
    a, b = float(seg.get("start", 0)), float(seg.get("end", 0))
    f_vals = np.array([f for t, f in f0 if a <= t <= b]) if f0 else np.array([])
    dur = max(0.0, b - a)
    if f_vals.size >= 10 and baseline:      # < 0.1 s of voiced audio says nothing about pitch
        out["f0_ratio"] = round(float(np.median(f_vals)) / baseline, 2)
        out["f0_iqr_ratio"] = round(float(np.subtract(*np.percentile(f_vals, [75, 25])) / baseline), 2)
        if dur >= 1.0:                       # slopes over a few frames are noise
            f_t = np.array([t for t, f in f0 if a <= t <= b])
            out["f0_slope_hz_s"] = round(float(np.polyfit(f_t, f_vals, 1)[0]), 1)
    e = [(t, v) for t, v in (energy or []) if a <= t <= b]
    if len(e) >= 3:
        ts = np.array([x[0] for x in e]); db = 20 * np.log10(np.array([x[1] for x in e]) + 1e-9)
        if dur >= 1.0:
            out["energy_slope_db_s"] = round(float(np.polyfit(ts, db, 1)[0]), 1)
        out["energy_range_db"] = round(float(db.max() - db.min()), 1)
    if prev_end is not None:
        out["pause_before_s"] = round(max(0.0, a - prev_end), 2)
    if next_start is not None:
        out["pause_after_s"] = round(max(0.0, next_start - b), 2)
    text = seg.get("text", "")
    chars = len([c for c in text if c.strip() and c not in "，。！？、；：“”‘’（）《》…—,.!?;:\"'()"])
    out["rate_cps"] = round(chars / max(0.2, dur), 2)
    words = seg.get("words") or []
    if len(words) >= 6 and dur >= 1.0:
        mid = (a + b) / 2
        first = sum(1 for w in words if w["start"] < mid)
        second = len(words) - first
        t1, t2 = max(0.05, mid - a), max(0.05, b - mid)
        out["rate_accel"] = round((second / t2) / max(1e-6, first / t1), 2)
        probs = [w.get("prob") for w in words if w.get("prob") is not None]
        if probs:
            out["word_prob"] = round(float(np.mean(probs)), 2)
            out["low_conf_words"] = [w["word"] for w in words if (w.get("prob") or 1.0) < 0.5][:6]
    return out


def add_prosody(asr, audio, sr=16000):
    """Attach the pitch track, the speaker's baseline and per-utterance prosody to an asr dict."""
    f0 = f0_series(audio, sr)
    segs = asr.get("segments") or []
    base = baseline_f0(f0, segs)
    asr["f0"] = f0
    asr["f0_baseline"] = None if base is None else round(base, 1)
    for i, seg in enumerate(segs):
        prev_end = segs[i - 1]["end"] if i else 0.0
        next_start = segs[i + 1]["start"] if i + 1 < len(segs) else None
        seg["prosody"] = segment_prosody(seg, asr.get("energy"), f0, base, prev_end, next_start, asr.get("duration", 0.0))
    asr["f0"] = f0[::5]      # 20 Hz is plenty for the per-instant lookups; the full track would double asr.json
    return asr


def pitch_ratio_at(asr, t):
    """Pitch at t relative to the speaker's baseline, or None when unvoiced / non-speech."""
    f0 = asr.get("f0") or []
    base = asr.get("f0_baseline")
    if not f0 or not base:
        return None
    segs = asr.get("segments") or []
    if segs and not any(s["start"] - 0.2 <= t <= s["end"] + 0.2 for s in segs):
        return None
    near = [(abs(tt - t), f) for tt, f in f0 if abs(tt - t) <= 0.15]
    return round(min(near)[1] / base, 2) if near else None


# ------------------------------------------------------------------------- vision probe
# A solid orange square: any model that actually sees the picture can name the colour.
PROBE_COLOR_BGR = (36, 138, 255)
PROBE_ANSWERS = ("橙", "橘", "oran")


def probe_image_bytes():
    ok, buf = cv2.imencode(".png", np.full((96, 96, 3), PROBE_COLOR_BGR, dtype=np.uint8))
    return buf.tobytes() if ok else b""


def probe_answer_sees_color(text):
    t = (text or "").lower()
    return any(w in t for w in PROBE_ANSWERS)


# ------------------------------------------------------------------------- language
INTERJECTION = re.compile(r"哎呦|哎哟|哎呀|我的妈|妈呀|天呐|天哪|卧槽|我去|我靠|我滴|唉|哎|嘿|哈|嗯|嘶|嚯|好家伙|我的天")
PROFANITY = re.compile(r"卧槽|他妈|妈的|傻逼|二逼|二b|傻b|尼玛|特么|tm|狗日|cnm|牛逼|nb|草|靠", re.I)
QUESTION = re.compile(r"[?？]|啥|什么|怎么|为什么|为啥|哪|是不是|对不对|难道|咋|行不行|能不能|几")
NEGATE = re.compile(r"不是|不对|你说我|没有|别|不行|咋|啥|凭什么")
AUDIENCE = re.compile(r"老铁|兄弟|家人们|铁子|宝子|网友|弹幕|大伙|大家|你们")
DEMAND = re.compile(r"少放|应该|必须|得|要|给我|赶紧|快点|不能|不要|记住")


def _ngrams(s, n=3):
    s = re.sub(r"[^\w一-龥]", "", s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def linguistic_tags(text, previous_texts=()):
    tags = []
    if not text:
        return tags
    if QUESTION.search(text):
        tags.append("疑问句")
    if INTERJECTION.search(text):
        tags.append("感叹/语气词")
    if PROFANITY.search(text):
        tags.append("粗口")
    if NEGATE.search(text):
        tags.append("反驳/否定")
    if AUDIENCE.search(text):
        tags.append("称呼观众")
    if DEMAND.search(text):
        tags.append("要求/纠正")
    grams = _ngrams(text)
    for prev in previous_texts[-6:]:
        pg = _ngrams(prev)
        if grams and pg and len(grams & pg) / max(1, len(grams)) >= 0.5:
            tags.append("重复前文")
            break
    return tags


# ------------------------------------------------------------------------- ranks
def add_ranks(kfs):
    """context['ranks'][key] = [rank (1 = most), n] across all keyframes of the job."""
    n = len(kfs)
    keys = {"audio_z_peak_1s": "loudness", "motion_z": "motion", "expr_intensity": "expression", "f0_ratio": "pitch"}
    for ckey, rname in keys.items():
        vals = [(k["context"].get(ckey) if ckey != "f0_ratio" else (k["context"].get("prosody") or {}).get("f0_ratio")) for k in kfs]
        pairs = sorted([(v if v is not None else -1e9, i) for i, v in enumerate(vals)], key=lambda p: (-p[0], p[1]))
        for rank, (_, i) in enumerate(pairs, start=1):
            if vals[i] is not None:
                kfs[i]["context"].setdefault("ranks", {})[rname] = [rank, n]
    return kfs
