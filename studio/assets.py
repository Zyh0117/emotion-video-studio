"""Model files: find locally, else copy from work/, else download through mirrors."""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

from studio import config

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
FERPLUS = "emotion-ferplus-8.onnx"

_GH = "https://github.com/opencv/opencv_zoo/raw/main/models/{zoo}/{name}"
_GH_MIRRORS = [f"https://ghfast.top/{_GH}", f"https://gh-proxy.com/{_GH}", f"https://ghproxy.net/{_GH}"]

MODELS = {
    YUNET: {"min_bytes": 200_000, "urls": [_GH.format(zoo="face_detection_yunet", name=YUNET)] + [u.format(zoo="face_detection_yunet", name=YUNET) for u in _GH_MIRRORS]},
    SFACE: {"min_bytes": 30_000_000, "urls": [_GH.format(zoo="face_recognition_sface", name=SFACE)] + [u.format(zoo="face_recognition_sface", name=SFACE) for u in _GH_MIRRORS]},
    # FER+ facial expression model (ONNX Model Zoo mirror on HF first: reachable from mainland China)
    FERPLUS: {"min_bytes": 30_000_000, "urls": [
        "https://hf-mirror.com/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
        "https://huggingface.co/onnxmodelzoo/emotion-ferplus-8/resolve/main/emotion-ferplus-8.onnx",
        "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    ]},
}


class ModelNotFound(RuntimeError):
    pass


def model_path(name):
    return config.MODELS_DIR / name


def _download(url, dest, min_bytes):
    req = urllib.request.Request(url, headers={"User-Agent": "emotion-video-studio/0.1"})
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        shutil.copyfileobj(resp, f, length=1 << 20)
    if not tmp.exists() or tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise IOError(f"downloaded file too small: {url}")
    tmp.replace(dest)


def ensure_model(name, progress=None):
    """Return the Path to models/<name>, fetching it if necessary."""
    spec = MODELS[name]
    min_bytes = spec["min_bytes"]
    dest = model_path(name)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)

    legacy = config.ROOT / "work" / name
    if legacy.exists() and legacy.stat().st_size >= min_bytes:
        shutil.copyfile(legacy, dest)
        return dest

    errors = []
    for url in spec["urls"]:
        if progress:
            progress(f"下载模型 {name} ← {url.split('/')[2]}")
        try:
            _download(url, dest, min_bytes)
            return dest
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            errors.append(f"{url.split('/')[2]}: {exc}")
    raise ModelNotFound(
        f"无法下载模型 {name}。请手动下载后放到 {dest}\n  来源: {spec['urls'][0]}\n  尝试记录: " + " | ".join(errors)
    )
