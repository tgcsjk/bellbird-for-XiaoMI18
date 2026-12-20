https://github.com/user-attachments/assets/77ac439b-33ad-436b-aca7-c312dbc2bb0a

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/"><strong>在线试听体验 ↗</strong></a>
</p>

# Bellbird

**让每一本书，都娓娓道来。**

Bellbird 是一款开源的 Android 朗读引擎，语音推理 100% 离线运行，支持 **VoxCPM2 2.0B**（48 kHz 朗读与音色克隆）和 **Ming 3.0 TTS 0.5B**（多音色 IP 合成）。主程序的 `INTERNET` 权限仅用于拉取轻量模型清单（`models.json`）和下载 Ed25519 签名 `.bbpack` 模型，零遥测，正文与音频永不离开设备。（`Bellbird-Detect.apk` 保持 0 权限 / 无 `INTERNET`。）

- **自然流畅的旁白与多音色模型。** 支持 VoxCPM2 2.0B（48 kHz 旁白、对白与音色克隆）以及 Ming 3.0 TTS 0.5B（多音色 IP 语音合成）。
- **在熟悉的阅读器里听小说。** Bellbird 支持 Android 系统 TTS，可接入 Reed、阅读（Legado）、静读天下等阅读器，熄屏也能接着听。
- **克隆音色，或用文字捏音色。** 用自己的录音克隆声音，也可以写一句「温暖的女声，语速稍慢，像在讲睡前故事」，设计喜欢的音色。

[▶ 试听《秋风旧信》](https://keanji-x.github.io/bellbird/?track=0#listen)

> [!NOTE]
> **小米 18 / SM8950（Hexagon V85）适配与优化分支 — 已发布 `v0.4.0-xiaomi18.2`。** 本分支为骁龙 8 Elite Gen 6（`SM8950` / `soc_id=735` / Hexagon V85，Android 17）补齐 Full-NPU 支持并完成全链路性能优化。已在小米 18（`M261DB`）实测：5 个 V85 子图全部启用 **`QnnHtpShared` 零拷贝**运行在 `qnn-htp-v85`，**`1.0×` 流式 RTF 从 `0.907 → 0.744`（`0` 断流）**，**`1.5×` 流式 RTF 从 `1.403`（`113` 次断流）→ `0.739`（`0` 断流）**，SenseVoice 盲测 **`CER = 0.0`**。
>
> 前往 **[GitHub Releases `v0.4.0-xiaomi18.2` ↗](https://github.com/tgcsjk/bellbird-for-XiaoMI18/releases/tag/v0.4.0-xiaomi18.2)** 下载分离版 **Core 主程序 APK + 签名 V85 `.bbpack` 模型包**（或可选的一体化 APK）。完整技术说明与源码构建步骤见 **[XIAOMI18.md](XIAOMI18.md)**。

## 小米 18（SM8950 / Hexagon V85）专属发布 `v0.4.0-xiaomi18.2`

本分支 Release **分别提供轻量主程序 APK 与独立签名模型包**（同时保留一体化直装 APK 可选）：

| 文件 | 大小 | 说明 | SHA-256 |
|---|---|---|---|
| `bellbird-v0.4.0-xiaomi18.2-qcom-arm64.apk` | `27.5 MiB` | **Core 轻量主程序 APK（推荐）**——含 QNN ABI v3 插件与 V85 运行库，不含模型权重，需搭配下方 `.bbpack` 使用 | `2a6524d9966bfcca9f3fb9ee4e5443a350bd85d168bfb5144ababdc3494b7596` |
| `bellbird-model-v0.4.0-xiaomi18.2-sd8eliteg6-v85.bbpack` | `1342.7 MiB` | **优化版 V85 Full-NPU 模型包**——slim `.qtts` + 5 个 V85 子图（`kv_max_seq=256`），Ed25519 签名校验 | `e178e686512d0d5b12665f0fa5503a34c76366bc797fcbb8990946cdfb7e7523` |
| `Bellbird-v0.4.0-xiaomi18.2-VoxCPM2-FullNPU-v85-arm64.apk` | `1370.2 MiB` | **All-in-One 一体化 APK（可选）**——单包内嵌模型与 V85 图，适合懒人直装 | `d0894c43316001d0f4fbd2246a606086678e3d9f196fc96569ff3d2abc142630` |
| `SHA256SUMS.txt` | `352 B` | 全部产物的 SHA-256 校验清单 | — |

### 小米 18 实测对比（`M261DB`, Android 17, `SM8950` / `v85`）

| 指标（round 2 命中 KV 缓存，默认 `--accel-perf balanced`） | 初版 `v0.4.0-xiaomi18.1` (`v85-final`) | 优化版 `v0.4.0-xiaomi18.2` (`v85-opt`) | 变化 |
|---|---|---|---|
| **1.0× 流式 RTF / TTFA / 断流** | `0.9071` / `528 ms` / `1` | **`0.7436`** / **`374 ms`** / **`0`** | 保持低功耗 `Balanced` |
| **1.5× 流式 RTF / TTFA / 断流** | `1.4027` / `520 ms` / `113` | **`0.7391`** / **`317 ms`** / **`0`** | 仅冷态自动升 `Sustained` |
| **LM 单 patch 耗时（Balanced / Sustained）** | `70.3 / 50.5 ms` | **`47.8 / 32.5 ms`** | **-32% / -36%** |
| **AudioVAE 单 patch 耗时（stream-sim / App 实测）** | `72.3 / 53.1 ms` | **`45.9–48.7 / 33.2 ms`** | **-33% / -38%** |
| **峰值内存 RSS（流式 / synth）** | `753 / 887 MB` | **`707 / 793 MB`** | **-46 ~ -94 MB** |
| **V85 图体积** | `1467.86 MiB` | **`1274.90 MiB`** | **-192.96 MiB (-13.15%)** |
| **E2E `synth`（`Sustained`, 11.84 s 音频）** | `8.06 s` (RTF `0.6804`) | **`6.13 s`** (RTF **`0.5176`**) | 较 CPU (`13.08 s`) 提速 **2.13×** |
| **SenseVoice 盲测 CER** | `0.0` | **`0.0`**（`pinyin_ser=0.0`，无削波） | 零精度回退 |

### 快速安装（小米 18）

- **方式一（推荐 · APK 与模型分离，后续升级主程序免重下模型）：**
  1. 安装 `bellbird-v0.4.0-xiaomi18.2-qcom-arm64.apk`。
  2. 将 `bellbird-model-v0.4.0-xiaomi18.2-sd8eliteg6-v85.bbpack` 下载到手机存储，打开 Bellbird → 选择 **「本地导入 / Local Folder」** 选中该 `.bbpack` 文件。
  3. 等待验签与加载完成（首页显示 **NPU**），然后点击「设为手机朗读引擎」。
- **方式二（单包直装）：** 直接安装 `Bellbird-v0.4.0-xiaomi18.2-VoxCPM2-FullNPU-v85-arm64.apk`。
- **HyperOS 后台防冻结设置：** 在「应用信息 → Bellbird」中开启 **自启动**，并将 **省电策略 / 后台运行** 设为 **无限制**，避免切到阅读器后被小米 `PowerKeeper` 冻结进程。

### AI 协作模型说明

本仓库的小米 18 适配、卡顿根因排查、`QnnHtpShared` 零拷贝实现、V85 图量化优化及文档整理由以下 AI 模型协同完成：

- **Google Antigravity（Orchestrator）**
  - 规划模型：**Gemini 4 Neon (XHigh)**（`gemini-4-neon-xhigh`）
  - 执行与子代理模型：**Gemini Helium (High)**（`gemini-helium-high`）
- **GPT-6.3 Astra**
- **DeepSeek-V4.1 Flash**

## 下载与安装

<!-- support:start -->
支持具备原生 W4A16 的高通骁龙旗舰芯片（v81 / v79 / v75 / v73，骁龙 8 Gen 2 及以上）；不支持 v69（8+/8 Gen 1 及更早）与纯 CPU 通用包；天玑等非高通芯片规划走 Vulkan GPU。 [安装指南 ↗](https://keanji-x.github.io/bellbird/download.html?lang=zh)

1. **安装 1 个高通多架构主程序 APK（`v0.4.0` 即将发布）。** [查看 GitHub Releases ↗](https://github.com/keanji-x/bellbird/releases)
2. **打开 Bellbird，在全屏模型页选源直下 `.bbpack`。** 支持 [国内站 ModelScope](https://modelscope.cn/models/KeanjiX/bellbird)、[国际站 Hugging Face](https://huggingface.co/xiejiann/bellbird) 或本地文件夹导入。

| 芯片 | 架构 | 机型记录 | 模型状态 |
|---|---|---|---|
| 骁龙 8 Elite Gen 5 | `v81` |  | 即将发布 .bbpack |
| 骁龙 8 至尊版 | `v79` | 🟢 小米 15 | 即将发布 .bbpack |
| 骁龙 8 Gen 3 | `v75` | 🟡 联想 TB710FU | 即将发布 .bbpack |
| 骁龙 8 Gen 2 | `v73` |  | 即将发布 .bbpack |

🟢 项目实测　🟡 社区反馈　·　当前版本待验证
<!-- support:end -->

**开始听书**　安装高通多架构主程序 APK，打开 Bellbird 在应用内选源下载 `.bbpack` 模型（国内站 ModelScope / 国际站 Hugging Face / 本地文件夹导入），将 Bellbird 设为系统首选朗读引擎，再到阅读器里选择「系统朗读」。

## 试听

以下片段由小米 15 在本地生成，点击可听原声并查看同步字幕。

[秋风旧信 · 温柔旁白](https://keanji-x.github.io/bellbird/?track=0#listen)　·　[夜色青石街 · 悬疑](https://keanji-x.github.io/bellbird/?track=1#listen)　·　[云海剑鸣 · 武侠](https://keanji-x.github.io/bellbird/?track=2#listen)　·　[英文试听](https://keanji-x.github.io/bellbird/en.html)

**音色使用提示**　请使用自己的录音或已获授权的声音，避免模仿可识别的真人。分享或商用前，请确认作品和音色的授权范围。

## 反馈与适配

遇到断音、加载失败或朗读异常时，请注明手机型号、系统版本、Core 主程序版本、`.bbpack` 模型 ID 与版本，以及使用的阅读器和倍速。提交前请移除个人信息和私人书稿。

[反馈问题](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml)　·　[提交设备记录](https://github.com/keanji-x/bellbird/blob/main/docs/AI_ONBOARDING.zh-CN.md)

当前支持具备原生 `W4A16` 的高通骁龙旗舰芯片：**`v81`**（骁龙 8 Elite Gen 5）、**`v79`**（骁龙 8 至尊版）、**`v75`**（骁龙 8 Gen 3）与 **`v73`**（骁龙 8 Gen 2；骁龙 8s Gen 3/4 与 7+ Gen 3 仍为 `detect_only`，待实机验证 `soc_id`）。明确不支持 **`v69`**（骁龙 8+/8 Gen 1 及更早，缺少原生 `W4A16`）与纯 CPU 通用分发包。联发科天玑（如 9400+）因 NeuroPilot SDK 闭源（需 NDA）且实测设备上未向第三方应用开放 `libneuron*_adapter*.so`，规划后续独立走 Vulkan Compute GPU 路线。

## 开发与许可

Android 服务接入系统朗读，Rust 引擎负责语音合成，可选 ABI v3 插件提供 NPU 加速。GitHub Releases **仅分发 APK**（1 个高通多架构 Core APK + `Bellbird-Detect.apk` + `SHA256SUMS.txt`），GitHub Pages 托管静态站点与轻量 `models.json`，Ed25519 签名 `.bbpack` 模型与 `models.json` 由 [国内站 ModelScope](https://modelscope.cn/models/KeanjiX/bellbird) 和 [国际站 Hugging Face](https://huggingface.co/xiejiann/bellbird) 分发。

[从源码构建](https://github.com/keanji-x/bellbird/blob/main/docs/BUILD_APK.zh-CN.md)　·　[引擎架构](https://github.com/keanji-x/bellbird/blob/main/docs/HETEROGENEOUS_ARCHITECTURE.md)　·　[适配新芯片](https://github.com/keanji-x/bellbird/blob/main/docs/CONTRIBUTING_NPU.zh-CN.md)

感谢 [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) 和 [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai)。Bellbird 代码采用 [Apache 2.0](https://github.com/keanji-x/bellbird/blob/main/LICENSE) 许可。
