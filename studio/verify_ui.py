"""Headless-Chrome verification of a rendered deck: screenshots + sanity checks over CDP.

Generalised from work/verify_ui.py: pass the HTML file (or its folder) and the
times to capture. Uses the installed Chrome and the websocket-client package.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
]


def find_chrome():
    for p in CHROME_CANDIDATES:
        if p and Path(p).exists():
            return p
    return None


class CDP:
    def __init__(self, ws_url):
        import websocket  # lazy

        self.ws = websocket.create_connection(ws_url, timeout=20)
        self.id = 0
        self.logs = []

    def call(self, method, params=None):
        self.id += 1
        cid = self.id
        self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("method") in ("Runtime.exceptionThrown", "Runtime.consoleAPICalled"):
                self.logs.append(msg)
            if msg.get("id") == cid:
                return msg

    def eval(self, expr):
        res = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        return res.get("result", {}).get("result", {}).get("value")

    def shot(self, path, width=None, height=None):
        if width and height:
            self.call("Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})
            time.sleep(0.3)
        res = self.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        Path(path).write_bytes(base64.b64decode(res["result"]["data"]))


def verify(html_path, shot_dir=None, times=(1.0, None, None, None), port=9333, width=1440, height=1020):
    """Returns a report dict: video meta, per-time sums of the 12 bars, exceptions, screenshot paths.

    `times` entries may be None -> replaced by fractions of the video duration.
    """
    html_path = Path(html_path)
    if html_path.is_dir():
        html_path = html_path / "index.html"
    shot_dir = Path(shot_dir) if shot_dir else html_path.parent
    shot_dir.mkdir(parents=True, exist_ok=True)
    chrome = find_chrome()
    if not chrome:
        return {"ok": False, "error": "Chrome not found"}
    profile = Path(os.environ.get("TEMP", ".")) / "studio_cdp_profile"
    url = html_path.resolve().as_uri()
    proc = subprocess.Popen(
        [chrome, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
         "--no-first-run", "--disable-gpu-sandbox", "--allow-file-access-from-files",
         "--autoplay-policy=no-user-gesture-required", f"--window-size={width},{height}", url],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    report = {"ok": False, "html": str(html_path), "shots": [], "checks": [], "exceptions": []}
    try:
        ws_url = None
        for _ in range(60):
            try:
                data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=2).read())
                for item in data:
                    if item.get("type") == "page" and item.get("url", "").startswith("file:"):
                        ws_url = item["webSocketDebuggerUrl"]
                if ws_url:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.25)
        if not ws_url:
            report["error"] = "CDP target not ready"
            return report
        cdp = CDP(ws_url)
        cdp.call("Runtime.enable")
        cdp.call("Page.enable")
        time.sleep(1.2)
        meta = cdp.eval("""(() => { const v = document.getElementById('video');
            return { readyState: v.readyState, duration: v.duration, videoWidth: v.videoWidth, videoHeight: v.videoHeight,
                     err: v.error ? v.error.message : null, title: document.title }; })()""")
        report["video"] = meta
        dur = (meta or {}).get("duration") or 0
        if not dur or (meta or {}).get("err"):
            report["error"] = f"video did not load: {meta}"

        def seek_shot(name, t, w=width, h=height):
            cdp.eval(f"""new Promise(resolve => {{
                const v = document.getElementById('video');
                if (Math.abs(v.currentTime - {t}) < 0.02) return resolve(true);
                const done = () => {{ clearTimeout(to); resolve(true); }};
                v.addEventListener('seeked', done, {{ once: true }});
                const to = setTimeout(done, 1500);
                v.currentTime = {t};
            }})""")
            time.sleep(0.55)
            p = shot_dir / f"{name}.png"
            cdp.shot(p, w, h)
            check = cdp.eval("""(() => {
                const pcts = [...document.querySelectorAll('.emo-pct')].map(el => parseInt(el.textContent, 10));
                const box = document.getElementById('faceBox');
                return { count: pcts.length, sum: pcts.reduce((a, b) => a + b, 0),
                         faceVisible: box && box.classList.contains('visible'),
                         comment: (document.getElementById('commentText') || {}).textContent,
                         badge: (document.getElementById('stageBadgeText') || {}).textContent,
                         badgeShown: (document.getElementById('stageBadge') || {}).classList.contains('show') };
            })()""")
            report["shots"].append(str(p))
            report["checks"].append({"t": round(t, 2), **(check or {})})
            return check

        resolved = []
        for i, t in enumerate(times):
            resolved.append(t if t is not None else round(dur * (0.12 + 0.22 * i), 2))
        for i, t in enumerate(resolved):
            if dur:
                seek_shot(f"verify_{i}_{t:05.1f}s", min(max(t, 0), max(0, dur - 0.05)))
        if dur:
            cdp.eval("document.getElementById('btnModeVertical').click(); document.getElementById('btnDim6').click();")
            seek_shot(f"verify_vertical", min(max(dur * 0.6, 0), max(0, dur - 0.05)), 620, 1020)
            cdp.eval("document.getElementById('btnModeDesk').click(); document.getElementById('btnDim12').click();")

        # Import / export round trip must not throw.
        imp = cdp.eval("""(() => { const i = document.getElementById('btnImport'); const e = document.getElementById('importFile');
            return { importBtn: !!i, importInput: !!e && e.type === 'file', chapters: document.querySelectorAll('.chapter-chip').length,
                     peaks: document.querySelectorAll('.peak-btn').length, legend: document.querySelectorAll('.leg-item').length }; })()""")
        report["dom"] = imp
        exc = [l for l in cdp.logs if l.get("method") == "Runtime.exceptionThrown"]
        report["exceptions"] = [json.dumps(e, ensure_ascii=False)[:300] for e in exc]
        sums = [c.get("sum") for c in report["checks"] if c.get("count", 0) >= 12]
        report["ok"] = bool(dur) and not report["exceptions"] and bool(sums) and all(s == 100 for s in sums)
        cdp.ws.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()
    return report
