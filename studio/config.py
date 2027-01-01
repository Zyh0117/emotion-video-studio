"""Configuration: built-in defaults <- config.json <- config.local.json <- environment.

Secrets (the API key) are only ever written to config.local.json, which is
git-ignored, and are redacted before anything is shown or logged.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
TEMPLATES_DIR = ROOT / "templates"
JOBS_DIR = ROOT / "jobs"
OUTPUT_DIR = ROOT / "output"
INPUT_DIR = ROOT / "input"
CONFIG_FILE = ROOT / "config.json"
CONFIG_LOCAL_FILE = ROOT / "config.local.json"

DEFAULTS = {
    "llm": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4.6v",
        "api_key": "",
        "temperature": 0.1,
        "concurrency": 3,
        "images": "auto",            # auto = probe once; on = always send stills; off = text-only model
        "audio_mode": "auto",        # auto = enable native MP3+frames sliding window for *omni* models
        "timeout": 180,
        "max_retries": 3,
        "rate_limit_retries": 6,     # extra attempts for HTTP 429 (free-tier models throttle hard); backoff up to 60 s
        "calibrate": False,          # off by default: text-only Pass C overwrote visual judgments in testing
    },
    "asr": {
        "provider": "local",          # "local" | "api" | "auto" (skip on Omni) | "skip" (energy only)
        "model": "small",             # local: tiny/base/small/medium/large-v3
        "language": "",               # "" = auto-detect, or "zh" / "en" / "ja"
        "beam_size": 3,               # 1 = greedy (fast); 3 = cleaner Chinese homophones; 5 = slowest
        "cpu_threads": 12,
        "split_pause": 0.45,          # split whisper segments at pauses >= this many seconds
        "base_url": "",               # api: OpenAI-compatible /audio/transcriptions (empty -> llm.base_url)
        "api_model": "",              # api: model name (empty -> provider default)
        "hf_endpoint": "https://hf-mirror.com",
    },
    "keyframes": {
        "budget": 60,
        "max": 120,
        "per_seconds": 4.5,           # balanced default (~52 kfs on 4 min); dense preset uses 2.5
        "min_gap": 1.0,
        "max_gap": 6.5,               # backfill widest gaps above this (up to budget) to avoid blind spots
        "frames_per_kf": 3,
        "frame_width": 768,
        "smoothing": 1,               # 0 = off, 1 = light shot-aware 3-tap, 2 = two passes
    },
    "reid": {
        "threshold": 0.363,           # SFace cosine similarity
        "min_track_frames": 8,
        "max_gap_frames": 15,
    },
    "cuts": {
        "threshold": None,            # None = adaptive max(18, mean + 6*std)
        "min_gap": 0.4,
        "freeze_diff": 0.25,
        "freeze_min": 0.4,
    },
    "output": {
        "copy_video": True,
    },
    "stage_a": {
        "parallel": False,           # face pass and whisper both want all cores; sequential is faster on laptops
    },
    "features": {
        "expression": True,          # local FER+ expression recognition on the subject (cues for text-only models)
    },
    "webui": {
        "port": 8765,
        "open_browser": True,
    },
}

# Address presets for the settings page. Never contains a key.
PRESETS = {
    "zhipu":     {"label": "智谱 BigModel", "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4.6v"},
    "dashscope": {"label": "阿里云百炼（Omni 推荐）", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen3.8-omni-flash"},
    "gemini":    {"label": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": "gemini-3.8-flash"},
    "openai":    {"label": "OpenAI",        "base_url": "https://api.openai.com/v1",             "model": "gpt-4.1-mini"},
    "custom":    {"label": "自定义",        "base_url": "", "model": ""},
}

DENSITY_PRESETS = {
    "balanced": {"label": "均衡", "hint": "推荐 · 4 分钟约 55–60 帧", "budget": 60, "per_seconds": 4.5, "max_gap": 6.5, "min_gap": 1.0},
    "dense":    {"label": "密集", "hint": "高敏 · 4 分钟约 90–100 帧", "budget": 100, "per_seconds": 2.5, "max_gap": 4.0, "min_gap": 0.8},
}

_ENV = {
    "STUDIO_LLM_BASE_URL": ("llm", "base_url"),
    "STUDIO_LLM_MODEL": ("llm", "model"),
    "STUDIO_API_KEY": ("llm", "api_key"),
    "STUDIO_ASR_PROVIDER": ("asr", "provider"),
    "STUDIO_ASR_MODEL": ("asr", "model"),
}

SECRET_KEYS = ("api_key",)


def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load(overrides=None):
    """Merged configuration; `overrides` is a dict of dotted-path -> value."""
    cfg = copy.deepcopy(DEFAULTS)
    cfg = _deep_merge(cfg, _read_json(CONFIG_FILE))
    cfg = _deep_merge(cfg, _read_json(CONFIG_LOCAL_FILE))
    for env, (section, key) in _ENV.items():
        if os.environ.get(env):
            cfg[section][key] = os.environ[env]
    for dotted, value in (overrides or {}).items():
        node = cfg
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return cfg


def save_local(patch):
    """Persist a partial config (dotted paths allowed) into config.local.json."""
    current = _read_json(CONFIG_LOCAL_FILE)
    merged = _deep_merge(current, {})
    for dotted, value in (patch or {}).items():
        if value is None or value == "":
            # Drop cleared keys entirely (e.g. the user removed the saved key).
            node = merged
            parts = dotted.split(".")
            for p in parts[:-1]:
                node = node.get(p, {})
            node.pop(parts[-1], None)
            continue
        node = merged
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    with open(CONFIG_LOCAL_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)
    return merged


def mask_secret(value):
    if not value:
        return ""
    if len(value) <= 8:
        return "****"
    return value[:3] + "…" + value[-4:]


def redact(cfg):
    """Copy of the config with secrets replaced by masks (safe to send to the UI)."""
    out = copy.deepcopy(cfg)
    for section in out.values():
        if not isinstance(section, dict):
            continue
        for k in SECRET_KEYS:
            if k in section:
                section[k] = mask_secret(section[k])
    return out


def has_key(cfg):
    return bool(cfg["llm"].get("api_key"))
