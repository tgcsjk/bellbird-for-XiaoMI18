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
> **Xiaomi 18 / SM8950 (Hexagon V85) fork.** This fork adds Full-NPU support for Snapdragon 8 Elite Gen 6 on Android 17. Verified on a Xiaomi 18 (`M261DB`): all five V85 subgraphs run on `qnn-htp-v85`; the same Chinese passage dropped from **13.08 s CPU to 7.96 s NPU** with CER 0.0 on both paths.
>
> This repository currently contains **source code only**; the tested APK and model assets are not published in Releases. See **[Xiaomi 18 adaptation notes & build instructions](XIAOMI18.md)**.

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
