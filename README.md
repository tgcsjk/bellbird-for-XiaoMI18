https://github.com/user-attachments/assets/37e2e178-ed76-4656-8d41-ede3e35868dd

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="https://keanji-x.github.io/bellbird/en.html"><strong>Live Listening Demo ↗</strong></a>
</p>

# Bellbird

**Give every book a voice.**

Bellbird is an open-source text-to-speech engine for Android with 100% offline inference. It supports **VoxCPM2 2.0B** (48 kHz TTS with voice cloning) and **Ming 3.0 TTS 0.5B** (multi-voice IP TTS) directly on your phone. `INTERNET` is used strictly for fetching the lightweight model catalog (`models.json`) and downloading Ed25519-signed `.bbpack` models — zero telemetry, and your text and audio never leave the device. (`Bellbird-Detect.apk` remains 0-permission / no `INTERNET`.)

- **Expressive narration & multi-voice models.** Run VoxCPM2 2.0B for expressive 48 kHz narration or Ming 3.0 TTS 0.5B for multi-voice IP speech.
- **Listen in your reader.** Select Android system TTS in apps such as Reed, Legado or Moon+ Reader. Keep listening with the screen off.
- **Create a voice.** Clone your own recording or describe the voice you want in words, such as “a warm voice reading a bedtime story at a gentle pace.”

[▶ Listen to Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen)

> [!NOTE]
> **Xiaomi 18 / SM8950 (Hexagon V85) Fork — Release `v0.4.0-xiaomi18.2`.** This fork adds Full-NPU support and streaming performance optimizations for Snapdragon 8 Elite Gen 6 (`SM8950` / `soc_id=735` / Hexagon V85) on Android 17. On Xiaomi 18 (`M261DB`), all five V85 subgraphs run on `qnn-htp-v85` with **`QnnHtpShared` zero-copy**: **`1.0×` streaming RTF dropped from `0.907 → 0.744` (`0` underruns)** in `Balanced`, **`1.5×` streaming RTF dropped from `1.403` (`113` underruns) → `0.739` (`0` underruns)**, and SenseVoice blind ASR stayed **`CER = 0.0`**.
>
> Download the separated **Core APK + signed V85 `.bbpack` model** (or the optional **All-in-One APK**) from **[GitHub Releases `v0.4.0-xiaomi18.2` ↗](https://github.com/tgcsjk/bellbird-for-XiaoMI18/releases/tag/v0.4.0-xiaomi18.2)**. Full engineering details & build guide: **[XIAOMI18.md](XIAOMI18.md)**.

## Xiaomi 18 (SM8950 / Hexagon V85) Release `v0.4.0-xiaomi18.2`

This fork ships **separated APK + model** assets (plus an optional All-in-One APK) for Xiaomi 18:

| Asset | Size | Purpose | SHA-256 |
|---|---|---|---|
| `bellbird-v0.4.0-xiaomi18.2-qcom-arm64.apk` | `27.5 MiB` | **Core APK (Recommended)** — QNN ABI v3 plugin + V85 runtime, zero weights; pair with `.bbpack` below | `2a6524d9966bfcca9f3fb9ee4e5443a350bd85d168bfb5144ababdc3494b7596` |
| `bellbird-model-v0.4.0-xiaomi18.2-sd8eliteg6-v85.bbpack` | `1342.7 MiB` | **Optimized V85 Full-NPU Model Pack** — slim `.qtts` + 5 V85 graphs (`kv_max_seq=256`), Ed25519-signed | `e178e686512d0d5b12665f0fa5503a34c76366bc797fcbb8990946cdfb7e7523` |
| `Bellbird-v0.4.0-xiaomi18.2-VoxCPM2-FullNPU-v85-arm64.apk` | `1370.2 MiB` | **All-in-One APK (Optional)** — single APK with model & graphs embedded | `d0894c43316001d0f4fbd2246a606086678e3d9f196fc96569ff3d2abc142630` |
| `SHA256SUMS.txt` | `352 B` | Combined checksum manifest | — |

### Performance on Xiaomi 18 (`M261DB`, Android 17, `SM8950` / `v85`)

| Scenario (warm KV cache, default `--accel-perf balanced`) | `v0.4.0-xiaomi18.1` (`v85-final`) | `v0.4.0-xiaomi18.2` (`v85-opt`) | Delta |
|---|---|---|---|
| **1.0× streaming RTF / TTFA / underruns** | `0.9071` / `528 ms` / `1` | **`0.7436`** / **`374 ms`** / **`0`** | Stays in low-power `Balanced` |
| **1.5× streaming RTF / TTFA / underruns** | `1.4027` / `520 ms` / `113` | **`0.7391`** / **`317 ms`** / **`0`** | Adaptive `Sustained` when cool |
| **LM per patch (`Balanced` / `Sustained`)** | `70.3 / 50.5 ms` | **`47.8 / 32.5 ms`** | **-32% / -36%** |
| **AudioVAE per patch (`stream-sim` / live App)** | `72.3 / 53.1 ms` | **`45.9–48.7 / 33.2 ms`** | **-33% / -38%** |
| **Peak RSS (`stream-sim` / `synth`)** | `753 / 887 MB` | **`707 / 793 MB`** | **-46 to -94 MB** |
| **V85 graph bundle size** | `1467.86 MiB` | **`1274.90 MiB`** | **-192.96 MiB (-13.15%)** |
| **E2E `synth` (`Sustained`, 11.84 s audio)** | `8.06 s` (RTF `0.6804`) | **`6.13 s`** (RTF **`0.5176`**) | **1.31× faster** (vs `13.08 s` CPU) |
| **SenseVoice blind ASR CER** | `0.0` | **`0.0`** (`pinyin_ser=0.0`, 0 clips) | No accuracy regression |

### Quick Install (Xiaomi 18)

- **Recommended (Core APK + Model Pack — no need to re-download the model on future app updates):**
  1. Install `bellbird-v0.4.0-xiaomi18.2-qcom-arm64.apk`.
  2. Download `bellbird-model-v0.4.0-xiaomi18.2-sd8eliteg6-v85.bbpack` to your phone, open Bellbird → choose **Local Folder / Import `.bbpack`**, and select the file.
  3. Wait for model verification & loading until the home screen shows **NPU**, then set Bellbird as your preferred system TTS engine.
- **Single-file option:** Install `Bellbird-v0.4.0-xiaomi18.2-VoxCPM2-FullNPU-v85-arm64.apk` directly.
- **HyperOS background tip:** Enable **Autostart** and set **Battery saver → No restrictions** for Bellbird in App Info, otherwise HyperOS `PowerKeeper` may freeze background synthesis a few seconds after switching to a reader app.

### AI Collaboration Credits

This Xiaomi 18 adaptation, root-cause diagnosis, QNN zero-copy implementation, graph optimization, and documentation were developed with assistance from:

- **Google Antigravity (Orchestrator)**
  - Planning model: **Gemini 4 Neon (XHigh)** (`gemini-4-neon-xhigh`)
  - Execution & subagent model: **Gemini Helium (High)** (`gemini-helium-high`)
- **GPT-6.3 Astra**
- **DeepSeek-V4.1 Flash**

## Download and install

<!-- support:start -->
Supports Qualcomm Snapdragon flagships with native W4A16 (v81 / v79 / v75 / v73, Snapdragon 8 Gen 2 and newer). v69 (8+/8 Gen 1 and earlier) and pure-CPU builds are unsupported; Dimensity is planned separately via Vulkan GPU. [Installation guide ↗](https://keanji-x.github.io/bellbird/download.html?lang=en)

1. **Install 1 Qualcomm multi-arch Core APK (`v0.4.0` coming soon).** [View GitHub Releases ↗](https://github.com/keanji-x/bellbird/releases)
2. **Open Bellbird and download `.bbpack` in-app.** Choose [ModelScope (CN)](https://modelscope.cn/models/KeanjiX/bellbird), [Hugging Face (Global)](https://huggingface.co/xiejiann/bellbird), or Local Folder.

| Chipset | Arch | Device history | Model status |
|---|---|---|---|
| Snapdragon 8 Elite Gen 5 | `v81` |  | .bbpack coming soon |
| Snapdragon 8 Elite | `v79` | 🟢 Xiaomi 15 | .bbpack coming soon |
| Snapdragon 8 Gen 3 | `v75` | 🟡 Lenovo TB710FU | .bbpack coming soon |
| Snapdragon 8 Gen 2 | `v73` |  | .bbpack coming soon |

🟢 Project test · 🟡 Community report · Current build awaiting device tests
<!-- support:end -->

**Start listening** — Install the Qualcomm multi-arch Core APK, open Bellbird to download a signed `.bbpack` model in-app (ModelScope CN, Hugging Face Global, or Local Folder), set Bellbird as your preferred Android text-to-speech engine, and select system TTS in your reader.

## Audio samples

These recordings were generated offline on a Xiaomi 15. Open a sample to follow along with the text.

[Harbor Dawn](https://keanji-x.github.io/bellbird/?lang=en&track=0#listen) · [Autumn Letters](https://keanji-x.github.io/bellbird/?lang=en&track=1#listen) · [Midnight Call](https://keanji-x.github.io/bellbird/?lang=en&track=2#listen) · [Chinese samples](https://keanji-x.github.io/bellbird/)

**Voice permissions** — Use your own recordings or voices you have permission to use. Avoid imitating identifiable people. Check rights to the text and voice before sharing recordings or using them commercially.

## Feedback and device support

For playback or loading problems, include your device model, Android version, Core APK version, `.bbpack` model ID/version, reader and playback speed. Remove personal details and private text before submitting.

[Report a problem](https://github.com/keanji-x/bellbird/issues/new?template=bug_report.yml) · [Contribute a device report](docs/AI_ONBOARDING.md)

Supported hardware covers Qualcomm Snapdragon flagships with native `W4A16`: **`v81`** (8 Elite Gen 5), **`v79`** (8 Elite), **`v75`** (8 Gen 3), and **`v73`** (8 Gen 2; Snapdragon 8s Gen 3/4 and 7+ Gen 3 remain `detect_only` pending real-device `soc_id` verification). **`v69`** (Snapdragon 8+/8 Gen 1 and earlier, lacking native `W4A16`) and pure-CPU generic builds are not supported. On MediaTek Dimensity (e.g. 9400+), the NeuroPilot SDK is closed-source (NDA-gated) and `libneuron*_adapter*.so` is not exposed to third-party apps on tested devices; Dimensity support is planned separately via Vulkan Compute GPU.

## Development and license

The Android service connects readers to the Rust speech engine, and optional ABI v3 plugins provide NPU acceleration. GitHub Releases ships **APKs only** (1 Qualcomm multi-arch Core APK + `Bellbird-Detect.apk` + `SHA256SUMS.txt`), GitHub Pages hosts static pages and `models.json`, and Ed25519-signed `.bbpack` models + `models.json` are distributed from [ModelScope (CN)](https://modelscope.cn/models/KeanjiX/bellbird) and [Hugging Face (Global)](https://huggingface.co/xiejiann/bellbird).

[Build from source](docs/BUILD_APK.md) · [Engine architecture](docs/HETEROGENEOUS_ARCHITECTURE.md) · [Add a chipset](docs/CONTRIBUTING_NPU.md)

Thanks to [OpenBMB VoxCPM2](https://github.com/OpenBMB/VoxCPM) and [Arm KleidiAI](https://gitlab.arm.com/kleidi/kleidiai). Bellbird code is available under the [Apache License 2.0](LICENSE).
