# Emotion Video Studio · 情绪观察台

把任意视频拖入本地网页（或通过 CLI 运行），自动产出可交互的「情绪观察台」单页 HTML：
- **实时人脸追踪框 + 主导情绪气泡**（按 `object-fit: contain` 精确贴合横/竖屏画面）
- **22 维精细情绪占比条 / 6 大类视图**（合计恒为 100%，支持按占比动态排序、滑轨滚动浏览与快切过渡）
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

- **原生音视频 Omni 滑窗模式（推荐，HTTP + Realtime WebSocket 双通道）**：接入 `qwen3.8-omni-flash`（HTTP 流式 MP3 切片）或 `qwen3.8-omni-flash-realtime`（百炼 WebSocket PCM16 实时通道，自动利用内置 `input_audio_transcription.completed` 听写与声学情绪辅助全局总结）时，自动将关键帧按 ≤20s / ≤6 帧打包为滑动窗口，发送真实原音频 + 带时间戳高清帧。模型能亲耳听出笑声、叹气、反讽与真实原话，彻底摆脱纯图文猜语气和 ASR 错字干扰；完成后再基于真实听写与总览图水印生成全局标题与章节。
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

## API 说明与模型推荐

本地阶段（人脸检测、认人、切镜、定格/片尾、Whisper 转写、FER+ 表情识别）**全部免费且离线运行**。只有「情绪标注与解说」这一步会调用你自己在设置页或 `config.local.json` 中配置的第三方 API（按各服务商计费，本项目不内置也不转发任何 Key）。

### 为什么模型选择直接决定准确率？

情感判断最关键的线索是**真实声音**（笑声、憋笑、叹气、反讽、音量骤升）。仅接收静态截图的视觉模型（VL）听不到音轨，只能靠画面 + 本地 ASR 推断，在游戏解说、吐槽、带梗视频上容易误判甚至脑补细节；而**原生音视频 Omni 模型**通过本项目的滑窗机制同时接收「真实 MP3 原音频 + 带时间戳高清帧」，准确率与性价比会有代差级提升。

### 推荐模型及原因

| 优先级 | 推荐模型 | 服务商 | 原音频 | 推荐原因与实测表现 |
|---|---|---|---|---|
| **首选** | **`qwen3.8-omni-flash`** | 阿里云百炼 | **支持（HTTP MP3）** | **综合最准、最快、最省钱**。原音频+高清帧滑窗批处理，直接听清笑声/反讽/原话，绕开 Whisper 错字；4 分钟视频实测仅 `12` 次调用、`~56K+7K` Token、`0` 错误、`0` 敏感词拦截，比 `glm-4.6v` 省 **3.5×–5.7×** Token。小瑕疵：个别爆发词形容略偏戏剧化（可用「微调当前节点」修正）。 |
| **实时优选** | **`qwen3.8-omni-flash-realtime`** | 阿里云百炼 | **支持（WS PCM16）** | **原生 Realtime WebSocket 通道已内置**（复用 `websocket-client`，自动转换 `wss://.../api-ws/v1/realtime`，兼容大小写 `Realtime`）。以 `modalities: ["text"]` 手动回合流式输入 16kHz PCM16 + 自动压缩 JPEG 帧，并提取内置 `input_audio_transcription.completed`（原话听写 + 声学情绪）辅助全局总结与日志展示。108s 连麦视频实测 `41/41` 全命中、`8` 次调用、`35.4K+4.5K` Token、`0` 报错。 |
| **备选** | `qwen3.5-omni-plus` | 阿里云百炼 | 支持（自动启用） | 语气理解细腻、同样原生听音，但实测在多帧 JSON 批处理下偶发漏听段落末尾台词，因此综合优先推荐 `qwen3.8-omni-flash`。 |
| **国际备选** | `gemini-3.8-flash` | Google Gemini | 取决于端点兼容 | OpenAI 兼容端点可用；默认仅对 `*omni*` 模型自动开启原音频滑窗，如需强制尝试原音频可将 `llm.audio_mode` 设为 `on`（取决于兼容端点是否支持 `input_audio`）。 |
| **次选（无音频）** | `glm-4.6v` / `qwen3-vl-plus` / `gpt-4.1-mini` | 智谱 / 百炼 / OpenAI | 不支持 | 纯图文模型，**听不到笑声和语气**。实测同一条 4 分钟视频上：`glm-4.6v` 易把看比赛误判成亲自操作、脑补细节、重叠时刻自洽率仅 `40.4%`，且易对游戏词（如「连杀/卧槽」）触发 `1301` 过滤（本项目已内置脱敏重试）；`qwen3-vl-plus` 在无音频测试中也出现明显画面/声音幻觉。仅建议已有对应额度时备用。 |
| **不推荐主力** | `glm-4.6v-flash` 等免费/轻量视觉版 | 智谱等 | 不支持 | 免费/轻量视觉档限流严格（频繁 `HTTP 429`），微表情区分度弱，常重复套话，适合体验流程或低要求测试，不适合追求准确率。 |

### 实测对比参考（同一条 4 分钟竖屏解说视频）

| 指标 | `glm-4.6v` 均衡（52 帧） | `glm-4.6v` 密集（90 帧） | **`qwen3.8-omni-flash`（60 帧）** |
|---|---:|---:|---:|
| 调用次数 | `55` 次 | `93` 次 | **`12` 次（11 个原音频窗口 + 1 次总结）** |
| Token（输入 + 输出） | `190K + 8.6K` | `321K + 11.7K` | **`56K + 7.1K`** |
| 耗时（复用本地追踪） | `133.8s` | `162.3s` | **`105.0s`** |
| 情绪种类 / 切换次数 | `9` 种 / `36` 次 | `8` 种 / `43` 次 | **`10` 种 / `52` 次** |
| 场景识别 | 误判为「CSGO 亲自操作」 | 泛化描述 | **准确识别「《无畏契约》二路解说」与主播名** |
| 错误 / `1301` 触发 | `0`（2 次脱敏救回） | `0`（1 次脱敏救回） | **`0`（零拦截）** |

> 注：以上表格为同一条 233s 竖屏解说视频的横向对比。另有一条 108s 连麦视频在 **`qwen3.8-omni-flash-realtime`**（WebSocket PCM16 通道）上的单次实测：**`8` 次调用（7 窗口 + 1 总结）、`35.4K + 4.5K` Token、累计请求耗时 `103.9s`、`41/41` 帧全命中、`0` 错误 / `0` 推断回退、覆盖 `8` 类主导情绪**（因视频时长不同，未混入上表直接横比）。不同视频题材与各平台后续模型迭代会导致具体耗时和计费略有差异。

### 各服务商接口参数对照

| 服务商预设 | `base_url` | `protocol` | 推荐 `model` | 建议模式 |
|---|---|---|---|---|
| **阿里云百炼（Omni 推荐）** | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `openai` | `qwen3.8-omni-flash` 或 `qwen3.8-omni-flash-realtime` | `audio_mode: auto`（`-realtime` 自动走 WS 通道） |
| **智谱 BigModel** | `https://open.bigmodel.cn/api/paas/v4` | `openai` | `glm-4.6v` | `images: auto`, `audio_mode: auto`（自动走图文） |
| **Google Gemini** | `https://generativelanguage.googleapis.com/v1beta/openai` | `openai` | `gemini-3.8-flash` | `images: auto`（视兼容端点支持情况） |
| **OpenAI** | `https://api.openai.com/v1` | `openai` | `gpt-4.1-mini` | `images: auto` |
| **Anthropic 兼容端点** | 填写服务商根地址（自动拼接 `/v1/messages`） | `anthropic` | 按服务商文档填写 | `images: auto`（不支持 MP3 `input_audio`） |

### 配置方式

**方式一：网页设置（推荐）**
1. 打开 `http://127.0.0.1:8765` → 点击右上角「设置」。
2. 在「预设」中选择 **阿里云百炼（Omni 推荐）**（或其他服务商）。
3. 粘贴 API Key → 点击「测试连接」，显示 `✓` 后即可使用。
4. Key 默认仅存放在当前会话内存；勾选「保存 Key 到本机」才会写入 `config.local.json`。

**方式二：配置文件（命令行适用）**

复制 `config.example.json` 为 `config.local.json` 并填入 Key（已被 `.gitignore` 忽略，**切勿提交到仓库**）：

```json
{
  "llm": {
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "model": "qwen3.8-omni-flash",
    "protocol": "openai",
    "api_key": "你的API_Key",
    "audio_mode": "auto",
    "images": "auto",
    "temperature": 0.1,
    "calibrate": false
  }
}
```

**方式三：环境变量临时覆盖（不落盘）**

支持 `STUDIO_API_KEY`、`STUDIO_LLM_BASE_URL`、`STUDIO_LLM_MODEL`（优先级高于 `config.local.json`）。

### 常见 API 报错排查

- **`HTTP 401` / Key 无效**：确认 Key 与 `base_url` 所属平台一致（如百炼 `sk-ws-...` / `sk-...` 需配 DashScope 端点，智谱需配 BigModel 端点）。
- **`HTTP 400 code 1301`（内容过滤）**：智谱等平台对游戏/吐槽词（如「连杀/卧槽」）较敏感，工具会自动脱敏重试；仍频繁触发建议切换百炼 `qwen3.8-omni-flash`。
- **`HTTP 429`（限流 / 余额不足）**：检查账号余额或资源包；免费/flash 模型可将 `llm.concurrency` 设为 `1`。
- **`HTTP 404 Model not exist` / `0` 帧命中**：项目已针对 `404` / `401` / `403` 与 `0` 帧命中启用快速失败，直接停在「请确认」页提示原因，不再静默生成默认模板网页。百炼的 `*realtime*` 模型会自动走 `wss://.../api-ws/v1/realtime`（含大小写规范化）；其他厂商私有 Realtime 协议需额外适配。
- **`Invalid video/audio` 或流式报错**：`qwen*-omni*` 自动走 `stream=true` + `enable_thinking=false`；如用自定义中转站不支持 `input_audio`，将「音视频模式」改为 `off` 即可退回经典逐帧模式。
- **纯文本模型兼容**：即使填入不支持图片的纯文本模型，只要 `llm.images` 保持 `auto`，系统也会在运行前用色块探针自动降级为纯文本模式（使用本地 FER+ 表情、音高/能量韵律、语言线索与相对排名）。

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

## 22 维情绪体系

6 大类共 22 维，已拆开正向高能「燃爆」与负面「暴怒」并补齐常见积极/社交情绪：`暴怒`、`恼火`、`烦躁`、`恐惧`、`紧张`、`尴尬`、`质疑`、`嫌弃`、`难过`、`无奈`、`无语`、`燃爆`、`错愕`、`惊喜`、`认真`、`平静`、`释然`、`期待`、`佩服`、`得意`、`感动`、`好笑`（映射至 6 大类：恼火 / 无奈 / 紧张 / 惊讶 / 平静 / 愉快）。定义见 [studio/dimensions.py](studio/dimensions.py)。

## 项目结构

```text
studio/
  cli.py               # 命令行入口（run / analyze / render / verify / eval / webui）
  pipeline.py          # 端到端编排（Stage A 本地分析 + Stage B Omni/VL 标注 + 渲染）
  config.py            # 配置合并、环境变量覆盖、预设与密度档位
  probe.py             # 帧精确顺序抽帧、Unicode 图像读写、PyAV MP3/PCM16 音频切片
  tracking.py          # YuNet 多脸追踪、切镜/定格/片尾检测、SFace 聚类与主角平滑轨迹
  asr.py               # faster-whisper（简体自动探测、防塌陷、幻觉过滤）与 API 转写
  features.py          # onnxruntime FER+ 推理、语音基线音高韵律、语言线索与排名
  keyframes.py         # 拐点触发 + 预算采样 + 超长间隔补洞 + 总览胶片条
  dimensions.py        # 22 维情绪与 6 大类映射、归一化与 VA 推算
  emotion_builder.py   # 组装观察台数据并执行镜头隔离平滑
  render.py            # 模板注入渲染自包含 HTML
  verify_ui.py         # 无头 Chrome CDP 截图与校验
  eval.py              # 与参考基准 emotion_data.json 评估对比
  llm/
    client.py          # OpenAI/Anthropic 客户端 + DashScope Realtime WS（流式 Omni、429 退避、1301 识别）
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
