# Emotion Video Studio · 情绪观察台

把任意视频拖入本地网页（或通过 CLI 运行），自动产出可交互的「情绪观察台」单页 HTML：
- **实时人脸追踪框 + 主导情绪气泡**（按 `object-fit: contain` 精确贴合横/竖屏画面）
- **16 维精细情绪占比条 / 6 大类视图**（合计恒为 100%，支持按占比动态排序与快切过渡）
- **全片情绪结构堆叠时间轴 + 戏剧张力曲线 + 章节速跳**
- **效价–唤醒度（Valence–Arousal）2D 轨迹图**
- **桌面 16:9 / 竖屏 9:16 预览切换**、微调抽屉、JSON 导入/导出

```
视频 ──► 人脸检测(YuNet) / 切镜 / 定格 / 片尾 ──► 跨镜头认人(SFace) ──► 语音转写(Whisper)
     ──► [选定主角] ──► 本地表情(FER+) + 拐点触发关键帧采样
     ──► 多模态标注（Omni 原音频+高清帧滑窗 / 经典 VL 图文 / 纯文本线索）
     ──► 镜头隔离平滑 ──► 自包含交互观察台 HTML
```

## 核心亮点

- **原生音视频 Omni 滑窗模式（推荐）**：接入 `qwen3.8-omni-flash` 等 Omni 模型时，自动将关键帧按 ≤20s / ≤6 帧打包为滑动窗口，通过纯 PyAV 截取真实 MP3 原音频切片 + 高清时间戳帧一并发送（流式接收、关闭思考加速）。模型能亲耳听出笑声、叹气、反讽与真实原话，彻底摆脱纯图文猜语气和 ASR 错字干扰；完成后再基于真实听写与总览图水印生成全局标题与章节。
- **拐点触发 + 密度档位切换**：内置 `balanced`（均衡，4 分钟约 55–60 帧）与 `dense`（密集，4 分钟约 90–100 帧）一键档位，结合音量/运动/FER+ 8 类概率一阶差分与最大间隔补洞算法，精准捕捉情绪突变。
- **多模式兼容**：除 Omni 外，同样支持 `glm-4.6v`、`qwen3-vl-plus`、`gpt-4.1-mini`、`gemini-3.8-flash` 等 OpenAI / Anthropic 兼容视觉接口，以及纯文本模型回退模式（自动探测图片能力，补全 FER+、音高斜率、语言线索与相对排名）。
- **本地全链路稳健性**：Windows 中文路径安全读写（`imencode`/`imdecode`）、帧定位零漂移顺序抽帧（兼容抖音 VFR/B 帧 MP4）、线程安全 `onnxruntime` FER+ 推理、Whisper 简体语种自动探测与幻觉过滤、`HTTP 429` 退避串行化与 `1301` 内容过滤脱敏重试、实时进度条 + 日志 + 停止/一键清空任务。

## 快速开始

需要 Python 3.10+（推荐 3.11–3.13）。

```bash
pip install -r requirements.txt
```

- **本地网页工具**：双击 `启动.bat`（或运行 `python -m studio webui`）→ 浏览器打开 `http://127.0.0.1:8765`
- **Windows 拖拽即出**：把视频文件拖到 `make.bat` 图标上
- **命令行**：

```bash
python -m studio run 视频.mp4                      # 多人视频会列出候选人物让你指定
python -m studio run 视频.mp4 --subject 1 --yes    # 指定 1 号人物直接运行
python -m studio run 视频.mp4 --mock --yes         # 不调用 API，离线模拟跑通全流程
python -m studio analyze 视频.mp4                  # 仅执行本地检测与转写
python -m studio render jobs/<任务>/                # 用已有 emotion_data.json 免 API 重渲染
python -m studio verify output/<任务>/              # 无头 Chrome CDP 截图与校验
python -m unittest discover -s tests                # 运行单元测试
```

首次运行会自动下载本地模型到 `models/`（已 git-ignore）：
- YuNet 人脸检测（~230 KB）
- SFace 跨镜头认人（~38 MB）
- FER+ 8 类表情识别 ONNX（~35 MB）
- faster-whisper `small`（~480 MB，默认镜像 `hf-mirror.com`）

## 配置大模型 API

网页右上角「设置」即可配置（预设包含 **阿里云百炼 Omni 推荐**、智谱 BigModel、Google Gemini、OpenAI、自定义）：

1. 选择预设 → 填入 API Key → 点击「测试连接」。
2. Key 默认仅保留在当前会话内存；勾选「保存 Key 到本机」才会写入 `config.local.json`（已被 `.gitignore` 忽略，**切勿提交到仓库**）。
3. 命令行使用可复制 `config.example.json` 为 `config.local.json` 后填写，或通过环境变量 `STUDIO_API_KEY`、`STUDIO_LLM_BASE_URL`、`STUDIO_LLM_MODEL` 覆盖。

### 关键配置项

| 配置键 | 默认值 | 说明 |
|---|---|---|
| `llm.base_url` / `llm.model` | 智谱 / `glm-4.6v`（预设推荐百炼 `qwen3.8-omni-flash`） | OpenAI 或 Anthropic 兼容端点 |
| `llm.audio_mode` | `auto` | `auto`（`*omni*` 模型自动开启原音频滑窗）/ `on` / `off` |
| `llm.images` | `auto` | `auto` 自动探测视觉能力 / `on` / `off` |
| `llm.temperature` | `0.1` | 低温度提升跨次判定一致性 |
| `llm.calibrate` | `false` | 可选纯文本 Pass C 全片审校（默认关闭，避免无图覆写视觉结果） |
| `asr.model` / `asr.language` | `small` / `""` | 本地 Whisper 模型与语种（空串自动探测，中文自动挂载简体提示词） |
| `keyframes.budget` / `per_seconds` / `max_gap` | `60` / `4.5` / `6.5` | 均衡档默认；可在设置页或确认页一键切换「均衡 / 密集」 |
| `keyframes.smoothing` | `1` | 镜头内隔离平滑次数（不跨切镜、不混入片尾或低置信帧） |
| `features.expression` | `true` | 本地 5 Hz FER+ 表情识别，用于拐点触发与线索补充 |
| `output.copy_video` | `true` | 是否复制视频到 `output/<任务>/` 便于整体分享 |

## 16 维情绪体系

`爆发`、`恼火`、`烦躁`、`恐惧`、`紧张`、`质疑`、`嫌弃`、`难过`、`无奈`、`无语`、`错愕`、`惊喜`、`认真`、`平静`、`期待`、`好笑`（映射至 6 大类：恼火 / 无奈 / 紧张 / 惊讶 / 平静 / 愉快）。定义见 [studio/dimensions.py](studio/dimensions.py)。

## 项目结构

```text
studio/
  cli.py               # 命令行入口（run / analyze / render / verify / eval / webui）
  pipeline.py          # 端到端编排（Stage A 本地分析 + Stage B Omni/VL 标注 + 渲染）
  config.py            # 配置合并、环境变量覆盖、预设与密度档位
  probe.py             # 帧精确顺序抽帧、Unicode 图像读写、PyAV 音频解码与 MP3 切片
  tracking.py          # YuNet 多脸追踪、切镜/定格/片尾检测、SFace 聚类与主角平滑轨迹
  asr.py               # faster-whisper（简体自动探测、防塌陷、幻觉过滤）与 API 转写
  features.py          # onnxruntime FER+ 推理、语音基线音高韵律、语言线索与排名
  keyframes.py         # 拐点触发 + 预算采样 + 超长间隔补洞 + 总览胶片条
  dimensions.py        # 16 维情绪与 6 大类映射、归一化与 VA 推算
  emotion_builder.py   # 组装观察台数据并执行镜头隔离平滑
  render.py            # 模板注入渲染自包含 HTML
  verify_ui.py         # 无头 Chrome CDP 截图与校验
  eval.py              # 与参考基准 emotion_data.json 评估对比
  llm/
    client.py          # 纯标准库 OpenAI/Anthropic 客户端（含流式 Omni、429 退避、1301 识别）
    prompts.py         # 全局理解、逐帧、Omni 原音频滑窗及审校提示词
    analyze.py         # Pass A/B/C 与 Omni 滑窗调度
    parse.py           # JSON 提取、权重校验与镜头隔离平滑
  webui/
    server.py          # 本地 HTTP + SSE 服务（支持停止、一键清空、中文任务名）
    index.html         # 拖拽上传、人物框选、档位切换、实时进度与日志 UI
templates/
  studio_template.html # 可交互情绪观察台前端模板
tests/                 # 单元测试（覆盖管线、特征、解析、客户端、Omni 与 Unicode I/O）
```

## 隐私与安全

- 请勿将 `config.local.json`、任何包含真实 API Key 的配置或个人视频素材提交到版本库。
- `input/`、`jobs/`、`output/`、`models/`、`work/`、`config.local.json` 均已加入 `.gitignore`。

## License

MIT
