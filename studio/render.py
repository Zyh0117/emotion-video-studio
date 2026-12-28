"""Render the observation deck: template + emotion data + face track -> one HTML file."""
from __future__ import annotations

import html as html_mod
import json
from pathlib import Path
from urllib.parse import quote

from studio import config

PH_EMOTION = "/*__EMOTION_DATA__*/null"
PH_TRACK = "/*__FACE_TRACK__*/null"
PH_VIDEO_SRC = "__VIDEO_SRC__"
PH_VIDEO_NAME = "__VIDEO_NAME__"


def _js(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</script>", "<\\/script>")


def build_html(job_dir, out_dir, video_name, emotion=None, track=None):
    """Writes out_dir/index.html and returns its Path. Data defaults to the job's json files."""
    job_dir, out_dir = Path(job_dir), Path(out_dir)
    if emotion is None:
        emotion = json.load(open(job_dir / "emotion_data.json", encoding="utf-8"))
    if track is None:
        track = json.load(open(job_dir / "track.json", encoding="utf-8"))
    tpl = (config.TEMPLATES_DIR / "studio_template.html").read_text(encoding="utf-8")
    for ph in (PH_EMOTION, PH_TRACK, PH_VIDEO_SRC, PH_VIDEO_NAME):
        assert ph in tpl, f"template placeholder missing: {ph}"
    page = tpl.replace(PH_EMOTION, _js(emotion), 1).replace(PH_TRACK, _js(track), 1)
    page = page.replace(PH_VIDEO_SRC, quote(video_name)).replace(PH_VIDEO_NAME, html_mod.escape(video_name))
    assert "/*__" not in page and "__VIDEO_" not in page, "unreplaced placeholder in output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "index.html"
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    return out
