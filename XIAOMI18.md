# Bellbird for Xiaomi 18（SM8950 / Hexagon V85）

本分支在原版 Bellbird 上补齐了 **小米 18 / 骁龙 8 Elite Gen 6（SM8950，Hexagon V85）** 的离线 Full-NPU 朗读支持。已在真机（Xiaomi 18，型号 `M261DB`，Android 17 / SDK 37）上完成端到端验证。

> **当前仓库仅推送源码。** 已构建的 APK 和模型资产没有上传到本仓库的 Releases；如需安装包或模型，请按“从源码构建”自行生成，或联系分支维护者。下面的硬件与验证数据对应本分支代码在真机上的实测构建。
>
> 接手维护的 Agent 请先读 [HANDOFF.md](HANDOFF.md)。

## 适配内容

- **SoC 与 NPU 识别**：新增 `sm8950`（`soc_ids=[735]`，`qnn_soc_model=113`，`hexagon_arch=85`，`target_tag=qnn:v85`）、`hexagon_arch=85`、`voice_soc_arches.h` 重新生成。
- **应用识别**：Android `DeviceModelGuide`、`Diagnostics`，Flutter 模型引导与中/英/西文案均支持 v85；Manifest 声明 NPU 硬件为可选。
- **构建配置**：新增 `build/profiles/voxcpm2-npu-v85.toml`；Core 多架构配置加入 V85 Stub/Skel 库；构建/导出测试补充 v85。
- **QNN 编译**：`compile_htp_offline.py` 对 V85 使用 `soc_model=113`（不向 QNN EP 2.9 传会报错的数字 `htp_arch`），从而成功生成 5 个 Full-Accel 子图：
  - `voxcpm2.base_lm.p0`
  - `voxcpm2.base_lm.p1`
  - `voxcpm2.res_lm`
  - `voxcpm2.locdit.b1`
  - `voxcpm2.locenc.b1`

运行环境：QAIRT / QNN `2.53.0`；离线导出/编译使用 Python `onnxruntime 1.32.0` + `onnxruntime-qnn 2.9.0`；Android APK 内的运行库来自 `onnxruntime-android-qnn` AAR `1.29.0` 与 `qnn-runtime 2.53.0` AAR；ONNX IR `10`。

## 真机验证结果

设备：Xiaomi 18（`M261DB` / `venice`），Android 17，SM8950，`soc_id=735`，cdsp arch `85`（`0x8285`），FastRPC 可用。最终二进制返回 `status=verified`、`auth_policy=authoritative`；测试未使用授权旁路。

### CPU vs Full-NPU（固定中文语料，同一模型）

| 指标 | CPU（`CpuOnly`） | NPU（`FullAccel(qnn:v85)`） |
| :--- | :---: | :---: |
| 端到端耗时 | 13.084 s | **7.958 s**（1.64×） |
| TTFA | 1009.50 ms | **408.16 ms** |
| RTF | 1.1050 | **0.6721** |
| 峰值 RSS | 1665.8 MB | **886.5 MB** |
| 音频 | 11.840 s / 48 kHz | 11.840 s / 48 kHz |
| SenseVoice CER | 0.0 | **0.0** |
| SNR（相对 CPU） | — | -0.92 dB |

- 5 个子图在 App 启动日志中全部显示 `BellbirdQnn: opened ... on qnn-htp-v85`，首页显示 **NPU**。
- 通过 Android `TextToSpeechService` 实际朗读 35 字中文，输出 12.83 s 音频，离线盲识别与原文（去标点）逐字一致，CER 0.0。
- 用户实机以 1.5× 速率连续调用系统 TTS 正常；日志可见 `stage=locdit backend=plugin`。
- 自动化测试：Python 173 passed、Rust `voice-hal` 90 passed、Rust workspace 326 passed（1 ignored）、Flutter 149 passed、Android `DeviceModelGuideTest` 通过、Clippy 无警告。

本地构建产物（未上传本仓库）：完整一体化 APK 大小 1,644,670,540 bytes，SHA-256 为 `f355a5b8791569a9e6fb4314c6a72f595190cece004d69e1397815fa6c079049`，版本 `0.4.0-xiaomi18.1-voxcpm2-fullnpu-v85`（`versionCode=401`，包名 `io.bellbird.tts`）。

## 安装与使用（自行构建后）

1. 安装构建出的 APK；如用电脑：`adb install -r Bellbird-v0.4.0-xiaomi18.1-VoxCPM2-FullNPU-v85-arm64.apk`。
2. 打开 Bellbird，等待首次模型加载（约 9–20 秒），首页右上角应显示 **NPU**。
3. 点击“设为手机朗读引擎”，或在系统「文字转语音」设置中把首选引擎设为 **Bellbird**。
4. **HyperOS 后台设置**：请在应用信息中开启“自启动”，并把省电策略/后台运行设为“无限制”。否则切到后台后，HyperOS 的 `PowerKeeper` 可能在几秒后冻结 `io.bellbird.tts` 进程（logcat 中可见 `freezeUid SUCCESS ... reason=tobg`）；这是小米后台冻结，不是模型或 NPU 崩溃。配置后即可后台朗读。

首次合成首句时，内置音色锚点校准可能额外耗时约 8 秒；之后会恢复正常。

## 从源码构建

构建环境：Ubuntu 24.04（WSL）、Android SDK/NDK、Flutter、Rust、QAIRT/QNN 2.53，以及对应 QNN/ORT 运行库。本仓库不分发高通专有运行库，也不附带签名私钥。

Profile：`build/profiles/voxcpm2-npu-v85.toml`。构建命令示例（路径按本机调整）：

```bash
python3 scripts/build-apk.py \
  --profile voxcpm2-npu-v85 \
  --mode all-in-one \
  --model /path/to/voxcpm2.qtts \
  --graph-dir /path/to/v85-final \
  --runtime-libs-dir /path/to/qnn-v85 \
  --ort-headers-dir /path/to/ort-headers \
  --version v0.4.0-xiaomi18.1 \
  --build-number 401 \
  --out-dir dist/release
```

`--graph-dir` 应包含由 `tools/qnn-locdit-export/compile_htp_offline.py --arch v85 ...` 生成的 5 个 V85 子图与 `accel_bundle_manifest.json`。模型权重需按项目既有流程从 VoxCPM2 原始权重打包为 `.qtts`。

## 已知范围

- 本分支只新增了已实测的小米 18 / SM8950 / V85 支持；未改动 `app/assets/models.json`、`build/release-manifest.json` 和网站下载路由，所以 App 内的在线模型目录里没有 v85 `.bbpack` 下载项。若要把 v85 合入上游公开发布，还需生成由项目信任密钥签名的 `.bbpack` 并登记模型目录/站点。
- 验证仅覆盖当前一台小米 18（SM8950 / Android 17）；其他 V85 机型或系统版本未测试。
- `cargo fmt --check -p voice-hal` 在当前环境的新版 rustfmt 下会对未改动的上游 `crates/voice-hal/build.rs` 报格式差异，故未列入通过项。
