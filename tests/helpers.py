"""Shared fixtures: a tiny synthetic job (faces / track / transcript) for the unit tests."""
from __future__ import annotations

import copy


def synthetic_job(duration=12.0, fps=10.0):
    """One subject visible throughout except 5.0–5.4 s; a cut at 6.0 s; an outro card at 10.0 s."""
    n = int(duration * fps)
    step = 1
    tracks = []
    boxes_a, boxes_b = [], []
    for k in range(n):
        t = k / fps
        if 5.0 <= t < 5.4 or t >= 10.0:
            continue
        cx = 0.5 + 0.01 * (k % 5)
        cy = 0.4
        box = [round(t, 4), cx, cy, 0.2, 0.3, 0.9, -0.05, 0.02]
        (boxes_a if t < 6.0 else boxes_b).append(box)
    tracks.append({"id": 0, "shot": 0, "n": len(boxes_a), "first_t": boxes_a[0][0], "last_t": boxes_a[-1][0], "boxes": boxes_a})
    tracks.append({"id": 1, "shot": 1, "n": len(boxes_b), "first_t": boxes_b[0][0], "last_t": boxes_b[-1][0], "boxes": boxes_b})
    faces = {
        "video": "clip.mp4", "width": 640, "height": 360, "fps": fps, "duration": duration, "step": step,
        "n_samples": n, "cuts": [6.0], "freeze_runs": [[9.0, 10.0]], "outro_start": 10.0,
        "shots": [{"start": 0.0, "end": 6.0}, {"start": 6.0, "end": 10.0}, {"start": 10.0, "end": duration}],
        "reid": "sface",
        "detections": [[round(k / fps, 3), [[0.5, 0.4, 0.2, 0.3, 0.9, -0.05, 0 if k / fps < 6.0 else 1]]] for k in range(0, n, 3)
                       if not (5.0 <= k / fps < 5.4 or k / fps >= 10.0)],
        "tracks": tracks,
        "persons": [{"id": 1, "tracks": [0, 1], "shots": [0, 1], "span": 9.6, "area": 0.06, "centrality": 0.9, "score": 1.0,
                     "minor": False, "best": {"t": 1.0, "box": [0.5, 0.4, 0.2, 0.3], "track": 0}, "first_t": 0.0, "last_t": 9.9, "thumbs": []}],
    }
    asr = {
        "provider": "local", "model": "small", "language": "zh", "text": "水太多了 汤呢",
        "segments": [{"start": 1.0, "end": 3.0, "text": "水太多了", "words": [{"word": "水", "start": 1.0, "end": 1.3}, {"word": "太多了", "start": 1.3, "end": 2.8}]},
                     {"start": 7.0, "end": 8.0, "text": "汤呢", "words": [{"word": "汤", "start": 7.0, "end": 7.4}, {"word": "呢", "start": 7.4, "end": 7.9}]}],
        "energy": [[round(k * 0.05, 3), 0.1 if not (7.0 <= k * 0.05 <= 8.0) else 0.6] for k in range(int(duration / 0.05))],
        "duration": duration,
    }
    return faces, asr


def synthetic_cfg(**over):
    from studio import config

    cfg = copy.deepcopy(config.DEFAULTS)
    for dotted, value in over.items():
        node = cfg
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = value
    return cfg
