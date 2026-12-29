"""Video/audio probing: metadata, random frame access, audio decode and energy."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def write_image(path, img, quality=85):
    """Write an image via imencode so non-ASCII Windows paths never fail silently."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"无法编码图像: {path}")
    path.write_bytes(buf.tobytes())
    return True


def read_image(path):
    """Read an image via imdecode so non-ASCII Windows paths work reliably."""
    path = Path(path)
    if not path.is_file():
        return None
    data = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def video_meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0 or n_frames <= 0:
        fps = fps if fps > 0 else 30.0
        n_frames = max(1, n_frames)
    return {
        "width": width,
        "height": height,
        "fps": fps,                      # full precision: timestamps derive from it
        "n_frames": n_frames,
        "duration": n_frames / fps,
    }


def grab_frames(path, times, meta):
    """Frames at the given timestamps from one sequential grab/retrieve pass.

    Avoids `CAP_PROP_POS_FRAMES` seeking because OpenCV GOP seeks land on the
    wrong frame on VFR / B-frame MP4s (e.g. Douyin exports), which desyncs
    keyframe stills, face crops, and debug overlays from track.json / asr.json.
    Returns {t: frame} keyed by the requested (rounded) times. Times past the
    end of the file fall back to the last decodable frame.
    """
    fps = meta["fps"]
    targets = []
    for t in sorted({round(float(t), 3) for t in times}):
        idx = min(max(0, int(round(t * fps))), max(0, meta["n_frames"] - 1))
        targets.append((idx, t))
    if not targets:
        return {}

    by_idx = {}
    for idx, t in targets:
        by_idx.setdefault(idx, []).append(t)
    last_idx = max(by_idx)

    cap = cv2.VideoCapture(str(path))
    out = {}
    pos = 0
    last = None
    while pos <= last_idx:
        if not cap.grab():
            break
        if pos in by_idx:
            ok, f = cap.retrieve()
            if ok and f is not None:
                last = f
                for t in by_idx[pos]:
                    out[t] = f
        pos += 1
    cap.release()
    if last is not None:
        for _, t in targets:
            out.setdefault(t, last)
    return out


def iter_frames(path, step=1):
    """Yield (frame_index, frame) for every `step`-th frame, skipping decode on others."""
    cap = cv2.VideoCapture(str(path))
    idx = 0
    step = max(1, int(step))
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield idx, frame
        idx += 1
    cap.release()


def extract_audio_mp3(path, t0, t1, sampling_rate=16000):
    """Extract a compact mono MP3 byte slice for [t0, t1] via PyAV (for native Omni audio models).

    Returns raw MP3 bytes, or b"" when the video has no audio stream or the range is empty.
    """
    import io
    import av  # lazy: heavy import

    t0 = max(0.0, float(t0))
    t1 = max(t0 + 0.1, float(t1))
    buf = io.BytesIO()
    got = 0
    with av.open(str(path)) as inp:
        if not inp.streams.audio:
            return b""
        a_in = inp.streams.audio[0]
        out = av.open(buf, mode="w", format="mp3")
        a_out = out.add_stream("mp3", rate=sampling_rate)
        res = av.AudioResampler(format="s16p", layout="mono", rate=sampling_rate)
        try:
            inp.seek(int(max(0.0, t0 - 1.0) * av.time_base))
        except Exception:  # noqa: BLE001
            pass
        for pkt in inp.demux(a_in):
            for fr in pkt.decode():
                ft = fr.time
                if ft is None or ft < t0:
                    continue
                if ft > t1 + 0.05:
                    break
                for rf in res.resample(fr):
                    rf.pts = None
                    for ep in a_out.encode(rf):
                        out.mux(ep)
                        got += 1
            else:
                continue
            break
        for rf in res.resample(None):
            rf.pts = None
            for ep in a_out.encode(rf):
                out.mux(ep)
                got += 1
        for ep in a_out.encode():
            out.mux(ep)
            got += 1
        out.close()
    return buf.getvalue() if got else b""


def extract_audio_pcm(path, t0, t1, sampling_rate=16000):
    """Extract raw signed-16-bit mono little-endian PCM bytes for [t0, t1] via PyAV (for Realtime WebSocket models)."""
    import av  # lazy: heavy import

    t0 = max(0.0, float(t0))
    t1 = max(t0 + 0.1, float(t1))
    chunks = []
    with av.open(str(path)) as inp:
        if not inp.streams.audio:
            return b""
        a_in = inp.streams.audio[0]
        res = av.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
        try:
            inp.seek(int(max(0.0, t0 - 1.0) * av.time_base), any_frame=False, backward=True)
        except Exception:  # noqa: BLE001
            pass
        for frame in inp.decode(a_in):
            if frame.pts is None:
                continue
            ft = float(frame.pts * frame.time_base)
            if ft + (frame.samples / max(1, frame.sample_rate)) < t0:
                continue
            if ft > t1 + 0.05:
                break
            for rf in res.resample(frame):
                chunks.append(rf.to_ndarray().tobytes())
        for rf in res.resample(None):
            chunks.append(rf.to_ndarray().tobytes())
    return b"".join(chunks)


def load_audio(path, sampling_rate=16000):
    """Mono float32 PCM at `sampling_rate` via PyAV (no ffmpeg executable needed).

    Decoded here rather than through faster_whisper.decode_audio so the tool
    does not depend on which PyAV version that helper was written against.
    """
    import av  # lazy: heavy import

    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
        for frame in container.decode(container.streams.audio[0]):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray())
        for resampled in resampler.resample(None):  # flush
            chunks.append(resampled.to_ndarray())
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=-1).reshape(-1).astype(np.float32) / 32768.0


def audio_energy(audio, sampling_rate=16000, hop=0.05):
    """RMS loudness curve as [[t, rms], ...] at 1/hop Hz."""
    if audio is None or len(audio) == 0:
        return []
    hop_n = max(1, int(sampling_rate * hop))
    n = len(audio) // hop_n
    if n == 0:
        return [[0.0, float(np.sqrt(np.mean(audio ** 2)))]]
    rms = np.sqrt(np.mean(audio[: n * hop_n].reshape(n, hop_n) ** 2, axis=1) + 1e-12)
    return [[round(i * hop, 3), float(v)] for i, v in enumerate(rms)]


def energy_lookup(curve):
    """Return f(t) -> log-RMS z-score at time t (linear interpolation)."""
    if not curve:
        return lambda t: 0.0
    ts = np.array([c[0] for c in curve], dtype=np.float64)
    vals = np.log(np.array([c[1] for c in curve], dtype=np.float64) + 1e-9)
    mean, std = float(vals.mean()), float(vals.std()) or 1.0
    z = (vals - mean) / std

    def lookup(t):
        return float(np.interp(t, ts, z))

    return lookup
