"""Command line entry: run / analyze / webui / render / eval / verify."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from studio import config


def _utf8_stdout():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def _printer():
    last = {"line": ""}

    def progress(stage, frac, message):
        if stage in ("faces", "asr"):
            line = f"  [{stage}] {int(frac * 100):3d}% {message}"
            if frac >= 1.0:
                print(f"\r{line:<70}")
                last["line"] = ""
            else:
                print(f"\r{line:<70}", end="", flush=True)
                last["line"] = line
        else:
            if last["line"]:
                print("\r" + " " * 70 + "\r", end="")
                last["line"] = ""
            print(f"  [{stage}] {message}")

    return progress


def _needs_selection(faces):
    return len([p for p in faces.get("persons") or [] if not p.get("minor")]) >= 2


def _print_persons(faces, sheet):
    print(f"  检测到 {len(faces['persons'])} 个人物（按重要性排序，缩略图见 {sheet}）：")
    for p in faces["persons"]:
        if p.get("minor"):
            continue
        print(f"    #{p['id']:<3d} 出现 {p['span']:6.1f}s  镜头 {p['shots']}  轨迹 {p['tracks']}")


# ------------------------------------------------------------------------ commands
def cmd_run(args):
    from studio import pipeline, tracking
    from studio.llm.client import LLMError

    cfg = config.load()
    if args.budget:
        cfg["keyframes"]["budget"] = args.budget
    if args.no_copy_video:
        cfg["output"]["copy_video"] = False
    job = pipeline.Job(args.video)
    progress = _printer()
    print(f"任务 {job.id}\n阶段 A：本地分析（人脸检测 + 认人 + 转写）")
    a = pipeline.stage_a(job, cfg, progress=progress)
    faces, transcript = a["faces"], a["asr"]
    if a.get("asr_error"):
        print(f"  [asr] 转写失败（已跳过，不影响流程）：{a['asr_error']}")
    print(f"  时长 {faces['duration']:.1f}s · {len(faces['shots'])} 个镜头 · 切镜 {faces['cuts']} · 片尾 {faces['outro_start']:.2f}s · 转写 {len(transcript['segments'])} 句")

    sheet = tracking.compose_subjects_sheet(job.dir, faces)
    if args.subject:
        selection = pipeline.selection_from_person(faces, args.subject)
        if not selection:
            print(f"没有编号为 {args.subject} 的人物"); return 2
    elif _needs_selection(faces):
        _print_persons(faces, sheet)
        if not args.yes:
            print("\n视频里有多个人物。请指定要分析的人物：")
            print(f"  python -m studio run \"{args.video}\" --subject <编号> --yes")
            print("  或用网页框选：python -m studio webui")
            return 2
        selection = pipeline.auto_selection(faces)
        print("  未指定人物（--yes），已自动选择得分最高者；可用 --subject 更换")
    else:
        selection = pipeline.auto_selection(faces)
        print("  只有一位主要人物，已自动选中")

    print("阶段 A2：主角轨迹 + 关键帧")
    track = pipeline.apply_selection(job, faces, selection, cfg, progress=progress)
    kfs = pipeline.plan_keyframes(job, faces, track, transcript, cfg, progress=progress)
    print(f"  关键帧 {len(kfs)} 个：" + " ".join(f"{k['t']:.1f}" for k in kfs))
    print(f"  胶片条：{job.path('filmstrip.jpg')}")

    if not args.yes:
        ans = input(f"将调用大模型 {len(kfs) + 1} 次（约 {len(kfs) * 3}-{len(kfs) * 4} 张图）。开始生成？[y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("已取消（本地分析结果已保存，可随时用 webui 继续）"); return 1
    if not args.mock and not config.has_key(cfg):
        print("未配置 API Key：请在 config.local.json 填写 llm.api_key，或运行 `python -m studio webui` 在设置页填写。可加 --mock 用模拟数据试跑。"); return 2

    print("阶段 B：大模型标注" + ("（模拟）" if args.mock else f" · {cfg['llm']['model']}"))
    t0 = time.time()
    try:
        emotion = pipeline.stage_b(job, faces, track, transcript, kfs, cfg, progress=progress, mock=args.mock)
    except LLMError as exc:
        print(f"大模型调用失败：{exc}"); return 3
    u = pipeline.usage_summary(job)
    if not args.mock:
        print(f"  用量：{u['calls']} 次调用 · 输入 {u['prompt_tokens']} tokens · 输出 {u['completion_tokens']} tokens")
    html = pipeline.finish(job, cfg, emotion=emotion, track=track, progress=progress)
    print(f"\n完成（{time.time() - t0:.0f}s）：{html}")
    if args.open:
        pipeline.open_path(html)
    return 0


def cmd_analyze(args):
    from studio import pipeline, tracking
    cfg = config.load()
    job = pipeline.Job(args.video)
    a = pipeline.stage_a(job, cfg, progress=_printer())
    faces = a["faces"]
    sheet = tracking.compose_subjects_sheet(job.dir, faces)
    _print_persons(faces, sheet)
    print(f"  切镜 {faces['cuts']} · 定格 {faces['freeze_runs']} · 片尾 {faces['outro_start']} · 认人方式 {faces['reid']}")
    if a.get("asr_error"):
        print(f"  转写失败：{a['asr_error']}")
    else:
        for s in a["asr"]["segments"][:8]:
            print(f"  [{s['start']:6.2f}-{s['end']:6.2f}] {s['text']}")
    return 0


def cmd_webui(args):
    from studio.webui import server
    server.serve(port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_render(args):
    from studio import render
    src = Path(args.target)
    if src.is_dir():
        job_dir, out_dir = src, Path(args.out) if args.out else config.OUTPUT_DIR / src.name
        emotion = track = None
        video = None
        fp = job_dir / "faces.json"
        if fp.exists():
            video = json.load(open(fp, encoding="utf-8")).get("video")
        if not video:
            print("找不到视频文件名（faces.json）"); return 2
    else:
        emotion = json.load(open(src, encoding="utf-8"))
        job_dir = src.parent
        out_dir = Path(args.out) if args.out else config.OUTPUT_DIR / job_dir.name
        video = emotion.get("meta", {}).get("video") or ""
    out = render.build_html(job_dir, out_dir, video, emotion=emotion)
    print(out)
    return 0


def cmd_eval(args):
    from studio.eval import compare, print_report

    def _load_emo(target):
        p = Path(target)
        if p.is_dir():
            p = p / "emotion_data.json"
        return json.load(open(p, encoding="utf-8")), p.parent

    auto, auto_dir = _load_emo(args.auto)
    ref, _ = _load_emo(args.ref)
    usage = None
    up = auto_dir / "usage.json"
    if up.is_file():
        u = json.load(open(up, encoding="utf-8")) or []
        usage = {
            "calls": len(u),
            "prompt_tokens": sum(int(x.get("prompt_tokens") or 0) for x in u),
            "completion_tokens": sum(int(x.get("completion_tokens") or 0) for x in u),
            "seconds": round(sum(float(x.get("seconds") or 0) for x in u), 1),
        }
    rep = compare(auto, ref)
    if usage:
        rep["usage"] = usage
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    else:
        print_report(rep, usage=usage)
    return 0 if rep["ok"] else 1


def cmd_verify(args):
    from studio import verify_ui
    rep = verify_ui.verify(args.target, shot_dir=args.shots)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return 0 if rep["ok"] else 1


# ---------------------------------------------------------------------------- main
def main(argv=None):
    _utf8_stdout()
    ap = argparse.ArgumentParser(prog="studio", description="情绪观察台一键工具：本地分析 + 多模态大模型标注")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="分析一条视频并生成观察台")
    r.add_argument("video")
    r.add_argument("--subject", type=int, help="要分析的人物编号（见 analyze 输出 / subjects.jpg）")
    r.add_argument("--yes", "-y", action="store_true", help="不询问：多人时自动选最高分人物，直接调用大模型")
    r.add_argument("--budget", type=int, help="关键帧预算（默认 24，上限 40）")
    r.add_argument("--mock", action="store_true", help="用模拟数据走通流程，不调用 API")
    r.add_argument("--open", action="store_true", help="完成后在浏览器中打开")
    r.add_argument("--no-copy-video", action="store_true", help="输出目录不复制视频（引用原路径）")
    r.set_defaults(func=cmd_run)

    a = sub.add_parser("analyze", help="只做本地分析（阶段 A），列出人物与转写")
    a.add_argument("video")
    a.set_defaults(func=cmd_analyze)

    w = sub.add_parser("webui", help="启动本地网页（拖拽 / 设置 / 框选 / 预览）")
    w.add_argument("--port", type=int)
    w.add_argument("--no-browser", action="store_true")
    w.set_defaults(func=cmd_webui)

    rd = sub.add_parser("render", help="用已有的 emotion_data.json 重新渲染（免 API）")
    rd.add_argument("target", help="任务目录 或 emotion_data.json")
    rd.add_argument("--out", help="输出目录（默认 output/<任务名>）")
    rd.set_defaults(func=cmd_render)

    ev = sub.add_parser("eval", help="对比自动结果与参考标注")
    ev.add_argument("auto")
    ev.add_argument("--ref", default=str(config.ROOT / "work" / "emotion_data.json"))
    ev.add_argument("--json", action="store_true")
    ev.set_defaults(func=cmd_eval)

    vf = sub.add_parser("verify", help="无头 Chrome 截图并校验观察台")
    vf.add_argument("target", help="index.html 或其目录")
    vf.add_argument("--shots", help="截图输出目录")
    vf.set_defaults(func=cmd_verify)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n已中断")
        return 130


if __name__ == "__main__":
    sys.exit(main())
