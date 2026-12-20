# Bellbird × 小米 18 适配项目交接文档（Agent Handoff）

> 最后更新：2026-12-21  
> 目标读者：接手本 fork 的下一位 AI Agent / 维护者。读完这一份即可继续工作；不需要翻之前的对话。  
> 仓库：<https://github.com/tgcsjk/bellbird-for-XiaoMI18>（上游：<https://github.com/keanji-x/bellbird>）  
> 功能提交：`4fd4d5e`（`feat(xiaomi18): add SM8950 / Hexagon V85 full-NPU support`）；基线：`f6d0c62`。当前 `main` 可能只比它多了本文件及少量文档提交。

---

## 0. TL;DR

- **已完成**：Bellbird 离线 TTS 在 **小米 18（Xiaomi 18，`M261DB`，Android 17，骁龙 8 Elite Gen 6 / SM8950 / Hexagon V85）** 上跑通 **5 子图 Full-NPU 推理**。全链路已完成：芯片识别 → 授权 → V85 图编译 → 模型打包 → APK 构建/安装 → 系统 TTS 朗读 → 离线盲识别校验。
- **现在在仓库里的**：已在 fork 的 `main` 推送源码、测试、构建配置、README 提示、`XIAOMI18.md`（功能提交 `4fd4d5e`）。**没有创建 Releases，也没有上传 APK 或模型**（用户明确取消）。本 `HANDOFF.md` 是本地新增的交接文档；独立文档提交在编写时因 deploy key 已失效而尚未推送（详见 §2）。
- **现在在本机、未上传的**：一份已经真机验证、仍安装在手机上的完整 APK，构建缓存，模型/图，验证日志。位置见 §6、§10。
- **最快复核方式**：看 `verification/verify-summary.md`（CPU/NPU 对照）、`verification/device-report-app.json`（`status=verified`/`auth_policy=authoritative`）和 `audio/`。真机完整 NPU 测试是 **PASS**。
- **最重要的三个限制/坑**：
  1. Android 17 不允许从普通 `adb shell` 直接调 NPU（QNN 会 `INVALID_CONFIG`/被调度器拒绝）；必须在前台 Android 应用里测，或使用真实 App。
  2. HyperOS 会在 Bellbird 退到后台约 4 秒后冻结进程（`freezeUid ... reason=tobg`）；用户自行在系统设置里给 Bellbird 开**自启动 + 后台/省电无限制**。当前代码**没有**加入前台服务；曾尝试但按用户要求回滚。
  3. 线上模型目录/站点仍没有 v85 `.bbpack` 下载项；当前可用 APK 是**内置模型的一体化包**，不依赖在线下载。公开发布前必须补 `.bbpack`/目录/站点/文档，或明确只发一体化 APK。

---

## 1. 任务背景与最终成果

用户最初问：“小米 18 能不能用 Bellbird TTS？”随后要求直接适配。完成目标：

1. 识别并授权 `SM8950`（Hexagon V85）作为原生 W4A16 芯片；
2. 将原项目仅支持 v73/v75/v79/v81 的导出、编译、构建、UI、诊断路径扩展到 v85；
3. 在真实小米 18 上导出 VoxCPM2 2.0B 的 5 个 V85 子图，并验证 NPU 实际执行；
4. 构建可安装的签名 APK，实际通过 Android 系统 TTS 朗读并经离线 ASR 检查；
5. 把源码整理到用户 fork。

### 最终真机结果（固定中文语料）

| 指标 | CPU（`CpuOnly`） | NPU（`FullAccel(qnn:v85)`） |
| :--- | ---: | ---: |
| 端到端耗时 | 13.084 s | **7.958 s**（1.64×） |
| TTFA | 1009.50 ms | **408.16 ms** |
| RTF | 1.1050 | **0.6721** |
| 峰值 RSS | 1665.8 MB | **886.5 MB** |
| 音频 | 11.840 s / 48 kHz | 11.840 s / 48 kHz |
| SenseVoice CER | 0.0 | **0.0** |
| 波形 SNR（相对 CPU） | — | -0.92 dB |

- 验证结论：**PASS**（`verification/verify-summary.json`）。
- App 启动时 5 个子图均出现 `BellbirdQnn: opened ... on qnn-htp-v85`；首页显示 `NPU`。
- 系统 TTS 实际输出 12.83 s 音频，离线识别 `你好欢迎使用小米十八窗外的雨停了阳光穿过树叶洒在安静的湖面上`，与测试原文去标点逐字一致。
- 用户自己在手机上确认“完全可以用了”，并用 1.5× 速率连续调用；抓到的 `BellbirdPerf` 日志可见 `stage=locdit backend=plugin`。

**权威验证数据**（不要拿早期调试数据当最终结果）：

- `D:\codex\outputs\Bellbird-Xiaomi18\verification\fg-final\`（实际平铺在 `verification/`）：`verify-summary.md/json`、`cpu.log`、`npu.log`、`device-report-app.json`、`device-report-app.md`
- `D:\codex\outputs\Bellbird-Xiaomi18\audio\Xiaomi18-CLI-{CPU,FullNPU}.wav`
- `D:\codex\outputs\Bellbird-Xiaomi18\audio\Xiaomi18-SystemTTS.wav`、`verification\system-tts-asr.txt`
- `D:\codex\outputs\Bellbird-Xiaomi18\verification\user-system-tts-BellbirdPerf.log`（用户实机测试）
- `D:\codex\outputs\Bellbird-Xiaomi18\app-home.png`（首页 NPU 徽标）
- 历史 `fg-hybrid` / `fg-full` 使用的是 `$BB/device-test` 里的临时授权旁路与旧 CLI；`final-build2.log` 是一次被取消的前台服务试验。它们**不是**最终结果，也不要基于它们继续。

---

## 2. 仓库与发布现状

- 远程 `main`：`https://github.com/tgcsjk/bellbird-for-XiaoMI18`；截至编写时远程 HEAD 为功能提交 `4fd4d5e`。
- 上游原仓库：`keanji-x/bellbird`
- 用户 fork 的默认分支是 `main`，由我们直接快进推送。
- **无 GitHub Releases、无 tags**（截至交接时；用户后来明确“不 release，只推 code”）。
- README 顶部已加 fork 提示（`> [!NOTE]`，在 release-catalog 自动生成的 `<!-- support:start -->` 块之外）并链接 `XIAOMI18.md`。
- `README` 中自动生成的支持列表仍是上游的 v81/v79/v75/v73；**没有**改 `build/release-manifest.json` / `site/`，因此 `scripts/release_catalog.py --check` 仍通过。若后续要对外发布，需要把 v85 正式并入 release manifest、site 路由、README 自动块和模型目录。
- `XIAOMI18.md` 是面向用户的适配/验证/构建说明；本文件是面向后续 Agent 的交接。README 顶部的说明和 `XIAOMI18.md` 都明确写了“当前仓库只有源码，APK/模型未发布”。
- 推送认证：本机 WSL 配置了 `fork` remote（SSH 别名 `github-xiaomi18`），使用的是用户当时在 fork → Deploy keys 添加的写入密钥。私钥不在仓库中。**如果用户已经删除 deploy key，后续 push 需要让用户重新授权**（添加新的 deploy key 即可；本机没有 PAT，也没有 `gh` CLI）。
- 在准备推送本 `HANDOFF.md`（以及 `XIAOMI18.md` 的版本修正）时，deploy key 已被移除，`git push` 返回 `Permission denied (publickey)`；所以本地新增了文档提交，但远程可能暂时还没有这份交接文档。若你正从 GitHub 阅读到此文件，说明后续已重新授权并推送；若只在本地看到，请直接用 `D:\codex\outputs\Bellbird-Xiaomi18\HANDOFF.md` 或重新添加 deploy key 后推送。
- 本地 Windows 检出 `D:\codex\bellbird` 已通过 `fork/main` 同步；WSL 检出 `~/bellbird-xiaomi18` 是主要工作区（分支 `xiaomi18-v85`）。

---

## 3. 代码改动地图

功能提交 `4fd4d5e`；核心文件与原因：

| 文件 | 改动 |
| :--- | :--- |
| `crates/voice-hal/soc_registry.toml` | 新增 `[[hexagon_arch]] arch=85`（`qnn:v85`、`default_qnn_soc_model=113`、`native_w4a16=true`）和 `[[soc]] sm8950`（`model_tokens=["SM8950"]`、`soc_ids=[735]`、`qnn_soc_model=113`、`hexagon_arch=85`、`status="verified"`）。 |
| `crates/voice-hal/include/voice_soc_arches.h` | 脚本重新生成：已知架构 5→6，v85 支持原生 W4A16。 |
| `crates/voice-hal/src/soc_registry.rs` | 新增单测：SM8950 命中 v85、拒绝把 SM8975 当 SM8950、冲突/仅数字候选 fail-closed。 |
| `crates/voice-hal/src/topology.rs` | 更新 Hexagon 架构能力单测覆盖 85。 |
| `crates/voice-hal/src/probe_report.rs` | 单测覆盖 `0x8c85` → 85。 |
| `app/android/app/src/main/kotlin/io/bellbird/tts/DeviceModelGuide.kt` | `SOC_GUIDE_SPECS` 新增 SM8950→v85；`W4A16_HEXAGON_ARCHES` 加 v85。 |
| `.../Diagnostics.kt` | `Target` 枚举新增 `V85`。 |
| `app/android/app/src/main/AndroidManifest.xml` | 新增 `<uses-feature android:name="android.hardware.npu" android:required="false" />`（Android 17 调度识别 NPU，但不排除 CPU-only 设备）。**没有**前台服务/权限。 |
| `app/lib/models/model_guide_info.dart` | `_w4a16Arches` 加 v85；用集合推导 `qnn:*` 匹配（原代码硬编码 v73–v81）。 |
| `app/lib/l10n/app_strings.dart` | 支持芯片范围文案加入 v85。 |
| `app/android/.../DeviceModelGuideTest.kt`、`app/test/model_selection_page_test.dart` | 增加 V85 支持/未授权不推荐 NPU 等测试；把原来用 `SM8950` 当“未知芯片”的测试改为 `SM9999`。 |
| `build/profiles/voxcpm2-core-qcom.toml` | 多架构可选运行库加入 `libQnnHtpV85Stub/Skel.so`，描述/注释加 v85。 |
| `build/profiles/voxcpm2-npu-v85.toml`（新） | 继承 `_voxcpm2_qnn_full`；`hexagon_arch="v85"`、`graph_dirs=["target/htp/v85"]`、`runtime_libs_dir="target/qnn-runtime/v85"`、`release_chip_slug="sd8eliteg6-v85"`。 |
| `scripts/build-apk.py`、`scripts/test_build_apk.py` | 报错示例/解析提示加 v85；profile 列表、core 多架构、release naming、bbpack 矩阵测试加 v85。 |
| `tools/qnn-locdit-export/compile_htp_offline.py` | **关键**：对 `target.name == "v85"` 不向 QNN EP 2.9 传数字 `htp_arch`（2.9 对 V85 报 `QNN_DEVICE_ERROR_INVALID_CONFIG`）；改用已注册 `soc_model=113`，由 QAIRT 选 V85。 |
| `tools/qnn-locdit-export/test_compile_htp_offline.py` | 参数化 v79/v85 的 B4/权重共享测试；验证 v85 不传 `htp_arch`；hexagon target 表断言 113/85。 |
| `README.md`、`README.zh-CN.md`、`XIAOMI18.md` | fork 说明、验证结果、构建与使用限制。 |
| `HANDOFF.md`（本文件） | Agent 交接。 |

**设计决策/边界**：

- `sm8950.status="verified"`：基于本机真实 V85 FullAccel + 系统 TTS 测试，最终二进制不再需要任何临时授权旁路。`verified` 会令 `authorize_accel()` 返回 `Authoritative`。不要在没有真机证据时扩大其含义。
- `DeviceModelGuide` 里 `chipQueryParam = "v85"`，但没有改动线上站点；该 URL 目前会落到站点“无匹配”状态。要公开发布时需同步改 `build/release-manifest.json`、`site/download.js`/`releases.js`/文案。
- `build/gradle` 中 `.bbpack` 的默认可信公钥是 `d80cfa1a9ab709d658684f760ce4f8f6e7af8290a0c9e247fe79762d6385e5ca`（`app/android/app/build.gradle.kts`）。**本机没有对应私钥**，所以本次没有制作可由当前 APK 导入的签名 `.bbpack`。

---

## 4. 模型与 V85 图：来源、指纹与复现

### 4.1 关键资产（WSL 缓存 `$BB = ~/.cache/bellbird-x18`）

| 路径 | 内容/大小 |
| :--- | :--- |
| `$BB/hf/` | 从 ModelScope/HF 下载的 VoxCPM2 原始权重（供导出） |
| `$BB/voxcpm2.qtts` | 原始完整打包模型，`1,997,747,008` bytes；模型指纹 `fp=5215db957d467e2a77190db37ea61783`；SHA-256 `b9ac4e151c2834d3f2e1aa87f03b2afbf256ef5cf4ba2609409f29db6e80b878` |
| `$BB/onnx/` | 导出后的 5 个 ONNX（以及 B4/声学变体、校准缓存） |
| `$BB/v85-final/` | **最终被 APK 使用**的 5 个 V85 图、`accel_bundle_manifest.json`、`htp_manifest.json`；总计约 1.5 GB，`model_fp=5215db...` |
| `$BB/qnnv85/` | arm64-v8a 运行库：`libonnxruntime.so`、`libQnnHtp.so`、`libQnnHtpV85Stub.so`、`libQnnHtpV85Skel.so`、`libQnnSystem.so` |
| `$BB/full-plugin/` | 5 个图 + 运行库 + 预编译 `libvoice_plugin_qnn.so` 的组合（测试用；不随仓库发布） |
| `$BB/qplugin/libvoice_plugin_qnn.so` | ABI v3 QNN 插件 |
| `$BB/ort/headers/` | ONNX Runtime C++ 头文件（Android QNN AAR 提取） |
| `$BB/asr-env/` | 离线 SenseVoice 识别环境 |

**版本信息**：

- 离线导出/编译主机环境：Python `onnxruntime 1.32.0`、`onnxruntime-qnn 2.9.0`；最终图 manifest 记录 `qnn_sdk_version=2.53.0`、`onnx_ir_version=10`。
- Android APK 运行库：`onnxruntime-android-qnn` AAR `1.29.0`（profile 的 `ort_aar_version`；构建成功）与 `qnn-runtime 2.53.0` AAR。不要把主机 ORT 1.32.0 当作 Android 包内库版本。
- `htp_manifest.json` 记录 `target_arch=v85`、`htp_arch=85`、`soc_model=113`、`native_w4a16=true`。

### 4.2 生成流程（总览）

完整历史脚本在 `$BB/export.sh`（它从 `$BB/src` 运行；`$BB/src` 是较早的快照，**复现时用当前仓库代码并把路径改到当前 repo**）。顺序：

1. **打包** VoxCPM2 权重为 `.qtts`：
   ```bash
   cd ~/bellbird-xiaomi18
   export PYTHONPATH=tools/qtts-packer
   python -m qtts_packer.cli pack --input "$BB/hf" --arch voxcpm2 --keep-encoder --output "$BB/voxcpm2.qtts"
   ```
   得到 `fp=5215db...`。
2. **导出 ONNX**（工具在 `tools/qnn-locdit-export/`）：
   - `export_real_locdit.py --hf-dir "$BB/hf" --out-dir "$BB/onnx" --precision w8a16 --batch-sizes 1,4`
   - `export_real_locenc.py --hf-dir "$BB/hf" --out-dir "$BB/onnx" --weight-bits 4 --retain-sensitive-int8`
   - `export_real_lm.py` 对 `seq_len=1,16`、`--max-seq 512`、校准缓存 `$BB/onnx/_calib_v2_cache.npz` 导出；然后把输出重命名/硬链为 `voxcpm2.locdit.b1.onnx`、`voxcpm2.locenc.b1.onnx`。产物在 `$BB/onnx`。
   - 精度事实：LocDiT 导出的主干配置为 w8a16；LocEnc 为 W4A16（部分敏感层保留 int8）；LM 分片使用 `onnxruntime-qnn` 的 `lm_weight_shared` 模式（`*.onnx` + `*.pf16.onnx`）。不要笼统声称“所有层都是 W4A16”。
3. **编译 V85 HTP 图**（使用当前仓库已包含 v85 修复的工具）：
   ```bash
   source ~/.local/share/bellbird-xiaomi18/environment.sh
   cd ~/bellbird-xiaomi18
   python tools/qnn-locdit-export/compile_htp_offline.py \
     --arch v85 \
     --in-dir "$BB/onnx" \
     --out-dir "$BB/v85-final" \
     --model-fp 5215db957d467e2a77190db37ea61783
   ```
   默认即编译 5 个 Full-Accel 子图：`base_lm.p0`、`base_lm.p1`、`res_lm`（三者 `lm_weight_shared`）、`locdit.b1`、`locenc.b1`。`--full-npu-b4` 会额外生成 B4 图；本次未使用/未验证 B4。`htp-final.log` 记录了 5 个图编译成功；`$BB/v85/` 是另一份同阶段产物，**最终用 `v85-final`**。
4. **构建 APK**（见 §5）：构建脚本会自动对模型做 Full-NPU slim 裁剪（`slim_npu=true`），从 811 个 tensor 中裁掉 563 个冗余 CPU 权重，得到约 `370,359,040` bytes、`fp=6e2691e2ae78566b1049c7555a5a1a3a` 的 slim `.qtts` 并内嵌 APK；原始 `voxcpm2.qtts` 不被修改。

---

## 5. 构建与签名

### 5.1 本机环境（Ubuntu 24.04 WSL）

- 环境初始化：`source ~/.local/share/bellbird-xiaomi18/environment.sh`
  - 设置 `BB=~/.cache/bellbird-x18`、`RUSTUP_HOME/CARGO_HOME/CARGO_TARGET_DIR`、`ANDROID_HOME/ANDROID_SDK_ROOT`、`JAVA_HOME`、`FLUTTER_*`、`PUB_CACHE`、`GRADLE_USER_HOME`、`BELLBIRD_KEYSTORE_DIR` 等。
  - 注意脚本以 `set -eo pipefail` 开头；在某些交互 shell 中直接 `source` 后 `ls` 失败会退出，可在子 shell 使用并加 `|| true`。
- Android SDK：`$BB/sdk`（platforms 35/36、build-tools 35/36、NDK `29.0.14206865`）；JDK 21：`$BB/jdk`；Flutter：`$BB/flutter`；Gradle 9.5.0：`$BB/gradle-9.5.0`；Rust toolchain：`$BB/rustup`。
- Flutter SDK 变得可识别的本机修复（为重新构建而做，未进仓库）：创建了 `$BB/sdk/platform-tools/adb` wrapper 和 `$BB/sdk/licenses/android-sdk-license`。`flutter doctor` 仍会提示缺 `cmdline-tools`，但不影响构建。
- `adb` 不在默认 WSL PATH；使用 `$BB/bin/adb`（会把 `push`/`pull` 的 WSL 路径转为 Windows 路径；**`install` 不转**，需 `adb install -r "$(wslpath -w <apk>)"`）。Windows 侧 adb 在 `D:\platform-tools\adb.exe`。
- Windows 没有可用 `git`（不在 PATH）；git 工作在 WSL 做。
- 签名：`BELLBIRD_KEYSTORE_DIR=~/.local/share/bellbird-xiaomi18/signing`（`bellbird-release.jks`、`key.properties`）；`app/android/key.properties` 为 gitignored。APK 证书 SHA-256：`d746bb5d4029975eda6e16d3c9f7dfc1d68ccc07b2766db473809065cfcf3331`，DN `CN=Bellbird Release, OU=Voice Engineering, O=Bellbird, L=Beijing, ST=Beijing, C=CN`。

### 5.2 一键重建命令

```bash
source ~/.local/share/bellbird-xiaomi18/environment.sh
export PATH="$BB/bin:$PATH"
cd ~/bellbird-xiaomi18
source "$BB/build-args.sh"
python3 scripts/build-apk.py "${opt[@]}"
# 或：bash ~/.local/share/bellbird-xiaomi18/build.sh
```

`$BB/build-args.sh` 当前内容等价于：

```bash
--profile voxcpm2-npu-v85 \
--mode all-in-one \
--model "$BB/voxcpm2.qtts" \
--graph-dir "$BB/v85-final" \
--runtime-libs-dir "$BB/qnnv85" \
--ort-headers-dir "$BB/ort/headers" \
--version v0.4.0-xiaomi18.1 \
--build-number 401 \
--out-dir "$BB/artifacts"
```

成功产物在 `$BB/artifacts/`：

- `Bellbird-v0.4.0-xiaomi18.1-VoxCPM2-FullNPU-v85-arm64.apk`（`1,644,670,540` bytes / 1.53 GiB）
- `SHA256SUMS.txt`：`f355a5b8791569a9e6fb4314c6a72f595190cece004d69e1397815fa6c079049`
- `build-receipt.json`（`versionCode=401`、`model_fp=6e2691e2...`、slim model 370,359,040 bytes、`target_tag=qnn:v85`、subgraphs、signer 等）

首次构建约 8 分钟（Gradle 441s，Rust 约 35s，其余为下载/打包；这台机器已缓存依赖，重构建会快很多）。构建脚本会在 `finally` 清理临时 staging；如果被强杀，需要手动检查并清理 `app/android/app/src/main/assets/` 残留以及 `app/build` 下的临时文件，确认 `git status` 干净。

**已知环境坑**：Flutter 构建过程中可能把 `app/pubspec.lock` 的 `pub.dev` URL 改写成 `pub.flutter-io.cn`，并更新个别传递依赖；本提交前已经还原过。重建后请 `git status`，不要把镜像 URL 变更提交进代码（除非明确要改）。

---

## 6. 本机路径与设备状态

> 这一节的绝对路径只适用于当前这台开发机；换机后请按相同结构重新放。仓库公开文件其他部分尽量不依赖本机用户目录。

- WSL 工作仓库：`~/bellbird-xiaomi18`（branch `xiaomi18-v85`，`origin`→上游，`fork`→用户 fork）。
- Windows 工作仓库：`D:\codex\bellbird`（已同步到 fork 的 `main`）。
- 输出/证据：`D:\codex\outputs\Bellbird-Xiaomi18\`
  - `Bellbird-v0.4.0-xiaomi18.1-VoxCPM2-FullNPU-v85-arm64.apk`
  - `SHA256SUMS.txt`、`build-receipt.json`
  - `ADAPTATION_REPORT.md`、`XIAOMI18.md`、`HANDOFF.md`、`bellbird-xiaomi18-v85.patch`
  - `verification/`、`audio/`、`logs/`、`app-home.png`
- WSL 构建环境/缓存：`~/.cache/bellbird-x18`（`BB`）；环境脚本：`~/.local/share/bellbird-xiaomi18/environment.sh`；签名：`~/.local/share/bellbird-xiaomi18/signing`；`build.sh` 在同目录。
- 手机：Xiaomi 18（`M261DB`，`venice`；Android 17，SDK 37，SM8950，`soc_id=735`，cdsp arch 85）。截至交接时，`adb` 连接正常（`$BB/bin/adb get-state` → `device`）。已安装 `io.bellbird.tts` 版本 `0.4.0-xiaomi18.1-voxcpm2-fullnpu-v85`（versionCode 401）；`settings get secure tts_default_synth` 当前是 `io.bellbird.tts`（用户设置）。临时测试包 `io.bellbird.x18probe`、`/data/local/tmp/bellbird-*`、探针外部数据均已清理；`log.tag.BellbirdPerf` 已重置为空。
- 不要随意覆盖用户手机上的 `io.bellbird.tts` 或改默认 TTS/电池设置；测试前先确认设备状态与用户意愿。

### 重新跑真机 NPU 验证（需要测试探针）

仓库自带的 `scripts/contrib-npu-verify.sh` 只有 ADB shell 模式，**在 Android 17 上无法测到 NPU**（见 §8）。本机保留了临时前台测试方案（不在仓库中）：

- 测试驱动源码/构建：`$BB/foreground/Probe.java`、`$BB/foreground/probe.apk`（由 `$BB/build-foreground2.sh` 生成，默认用 `$BB/device-test/target/android-dist/arm64-v8a/voice-cli`；该 CLI 已被替换为最终构建产物；要确保一致可 `CLI=~/bellbird-xiaomi18/target/android-dist/arm64-v8a/voice-cli bash $BB/build-foreground2.sh` 重建）。
- 测试脚本：`$BB/device-test/scripts/contrib-npu-verify.sh`（`device-test` 是带 `--foreground` 补丁的工作副本）、`$BB/verify-app.sh`（封装前台验证；用法：`bash $BB/verify-app.sh <label> <plugin_dir>`）。
- 准备数据：`$st=$(cat $BB/stage-path)`（当前为 `/mnt/d/codex/.bellbird-verify-v85.ma83KunR`），里面有 `voxcpm2.qtts`、`graphs/`、`Bellbird-DeviceTest.apk` 等；手机卸载探针后其 `/sdcard/Android/data/io.bellbird.x18probe/files` 已清空。
- 重新测试的步骤概要：
  1. `source ~/.local/share/bellbird-xiaomi18/environment.sh; export PATH="$BB/bin:$PATH"`；
  2. `$BB/bin/adb install -r "$(wslpath -w "$BB/foreground/probe.apk")"`；
  3. 把 `$st/voxcpm2.qtts` 推到 `/sdcard/Android/data/io.bellbird.x18probe/files/model.qtts`，把 `$st/graphs/*` 推到 `.../files/graphs/`（包括 manifest/全部图）；
  4. `bash $BB/verify-app.sh fg-retest $BB/full-plugin`，产物写到 `$BB/fg-retest/`。脚本会核对 APK 内 CLI、插件、图、模型 SHA 再运行 CPU/NPU。
- 注意：`$BB/full-plugin` 是 1.5GB 的本地组合目录；`$BB/qnnv85` 是运行时库；不要把私钥/探针文件提交。
- `$BB/bin/adb` 路径转换只处理 `push`/`pull`，`install` 需显式 `wslpath -w`。
- 用户恢复后台设置后，建议用真实 App 测试：`adb shell am start -W -n io.bellbird.tts/.MainActivity`，再调用 `TextToSpeech`（`$BB/client/BellbirdCheck.java` 可编译为 `client.jar`，通过 `app_process` 运行）或让用户从阅读器朗读。`logcat -s BellbirdQnn:I BellbirdPerf:V BellbirdTts:I`；`BellbirdPerf` 需要 `adb shell setprop log.tag.BellbirdPerf DEBUG`（测完重置）。

---

## 7. 真机验证的具体证据与复现说明

### 7.1 全 NPU CLI 验证（`fg-final`，权威）

- 方法：前台 Activity（`io.bellbird.x18probe`，`probe.apk` 内嵌最终 `voice-cli`、QNN 库、V85 插件，使用 `--plugin-dir lib --graph-dir graphs`）运行 CLI，CPU 与 NPU 各跑一次固定文本：`你好，欢迎使用小米十八。窗外的雨停了，阳光穿过树叶，洒在安静的湖面上。`（`verification/text.txt`）。
- 结果：见开头表与 `verification/verify-summary.md`。
- **验证脚本的结果**显示 `execution_profile=FullAccel(qnn:v85)`、`loc_dit_backend=qnn-htp-v85`、`bind_ms≈9005`、`cpu_loc_dit_loaded=false`、`cpu_loc_enc_loaded=false`。
- 结果 JSON 的 `snr_vs_cpu_db=-0.92`、`sensevoice_cer_cpu=0.0`、`sensevoice_cer_npu=0.0`。
- `device-report-app.json` 中 `registry_match` 应为 `status="verified"`、`auth_policy="authoritative"`；`collector.sandbox_context` 字面值是 `"shell"`（探测/报告代码的字段误标，不代表通过 ADB shell 跑的 NPU）。

### 7.2 真实 App / 系统 TTS

- 安装最终 APK，启动 App（`MainActivity`），等待加载完成；`logcat` 出现 5 条 `BellbirdQnn: opened voxcpm2.* on qnn-htp-v85`。
- 通过显式 `TextToSpeech(ctx,...,"io.bellbird.tts")`、`Locale.SIMPLIFIED_CHINESE`、`synthesizeToFile` 测试；输出 48 kHz / 12.83 s，离线 SenseVoice 识别完全一致。
- 注意：这次 system TTS 测试时 App 在前台；切到后台后测试时遇到 HyperOS 冻结（§8）。用户后续自行配置了自启动/后台无限制并确认可用；其 `BellbirdPerf` 日志记录在 `verification/user-system-tts-BellbirdPerf.log`（`stage=locdit backend=plugin`，两句 done、第三句 cancel）。
- 若重跑 `BellbirdCheck`：`$BB/client/BellbirdCheck.java` 的固定文案未变，`client.jar` 在 `$BB/client/client.jar`，可推到 `/data/local/tmp/...` 用 `app_process` 运行；该客户端不改默认引擎，但依赖已安装的 `io.bellbird.tts`。

### 7.3 自动化测试（都通过）

```bash
source ~/.local/share/bellbird-xiaomi18/environment.sh
export PATH="$BB/bin:$PATH"
cd ~/bellbird-xiaomi18

# Python（173 passed）
"$BB/venv/bin/python" -m pytest -q \
  tools/qtts-packer/tests tools/qnn-locdit-export/test_compile_htp_offline.py \
  tools/qnn-locdit-export/test_model_recipe.py scripts/test_verify_npu_summary.py \
  scripts/test_device_guide_sync.py scripts/test_build_apk.py \
  scripts/test_release_catalog.py scripts/test_bbpack.py

# Rust
cargo test -p voice-hal --features device-probe        # 90 passed
cargo clippy --workspace --all-targets -- -D warnings   # clean
cargo test --workspace                                 # 326 passed, 0 failed, 1 ignored

# Flutter（149 passed）
(cd app && flutter test --no-pub)

# Android 机型识别测试
(cd app/android && ./gradlew --no-daemon :app:testDebugUnitTest \
  --tests io.bellbird.tts.DeviceModelGuideTest)
```

- `python3 scripts/gen_soc_arches_header.py --check`、`scripts/release_catalog.py --check`、`git diff --check` 通过。
- `cargo fmt --check -p voice-hal` 在该环境的新版 rustfmt 下会对**未修改的上游** `crates/voice-hal/build.rs` 报 90+ 处格式化差异（正常 `cargo test`/`clippy` 通过）。不要无脑全仓 `cargo fmt`，会把无关文件搞脏；若必须过 fmt，先确认上游基线/固定 rustfmt 版本。

---

## 8. 关键坑与未解决/已回滚事项

### 8.1 Android 17 NPU 调度（必须知道）

- 在 Android 17 上，直接用 `adb shell` 运行 `voice-cli synth --plugin-dir ...` 调 NPU 会被系统 NPU 调度策略拒绝，表现为 QNN `QNN_DEVICE_ERROR_INVALID_CONFIG` 或加载失败；**不是 V85 图不兼容**。
- 把相同的 CLI 放进具有可见前台 Activity 的普通应用（`io.bellbird.x18probe`，非 shell UID，无特殊权限）后，V85 全部子图正常加载并执行。正式 App 本身也是通过前台 Activity 初始化后加载 NPU。
- 现有 `scripts/contrib-npu-verify.sh`（仓库版）没有前台模式；本机的 `$BB/device-test/scripts/contrib-npu-verify.sh` 是 fork 之外的测试补丁。若要向上游贡献验证脚本，应把 foreground 支持提交，或改进测试说明。
- `device-test` 中曾有临时授权旁路（旧 `soc_registry.toml status=detect_only` + `topology.rs` 的特定 SM8950 匹配覆盖），**没有进入主仓库**；最终 `fg-final` 与已装 App 的 HAL 已移除旁路并正常授权（`status=verified`）。不要再把旁路带回主仓库。

### 8.2 HyperOS 后台冻结（当前没有代码级修复）

- 现象（logcat）：`PolicyMaker(3503): uid=... pkg=io.bellbird.tts reason=freeze_able` → `AudioFlinger: state:frozen - no freeze activity` → `freezeUid SUCCESS ... reason=tobg`；约 4–5 秒后后台 TTS 停止推进，客户端超时。
- 这是 HyperOS 的后台冻结，前台朗读正常；用户确认通过**自启动 + 后台运行/省电无限制**解决（用户已自行处理）。
- 曾在最终构建后试过一版 `mediaPlayback` 前台服务补丁（`FOREGROUND_SERVICE` + `FOREGROUND_SERVICE_MEDIA_PLAYBACK`、`android:foregroundServiceType="mediaPlayback"`，在 `BellbirdTtsService.onSynthesizeText` 的 `ensureInitialized` 之前 `startForeground`，finally 里 `stopForeground`）；**在用户要求停止后，试验未完成、代码已回滚，不在本提交/已安装 APK 中**。`final-build2.log` 是那次中止构建的日志，可忽略。
- 若要继续做后台 FGS：需要验证 Android 12+ 后台启动 FGS 限制（TTS service 从后台被绑定，`startForeground` 可能抛 `ForegroundServiceStartNotAllowedException`；Android 17 还对后台音频有额外 WIU 要求），并为通知权限/通知渠道/停止生命周期做完整测试。不要直接假定 `startForeground` 可行。

### 8.3 模型目录/发布缺口（如果要做公开发布）

- `app/assets/models.json` 和 `site/models.json` 只有 v79/v75 target，没有 v85；`app/lib/screens/model_selection_page.dart` 按 `hexagonArch` 精确查 targets。全内置 APK 正常，但进入模型管理/在线下载页时 v85 没有可下载项。
- `build/release-manifest.json` 没有 `sm8950` 设备/ v85 支持范围；`site/releases.js`/`download.js`/README 自动块仍是 v73–v81；`?chip=v85` 在下载站暂无对应页面。若要公开发布必须同步：加 target/device/scope/alias，更新生成物（`python3 scripts/release_catalog.py`）与相关文档，并跑 `--check`。
- 没有可用的签名私钥：默认 `.bbpack` 公钥在 `app/android/app/build.gradle.kts`（`d80cfa1a...`），私钥不在本机。制作可导入的 v85 `.bbpack` 要么拿到对应私钥，要么添加自己的 Ed25519 公钥（Gradle 属性 `bellbird.bbpackPubKeys` 或改默认公钥）并重编 APK/Core。
- 本次 `voxcpm2-npu-v85` profile 是 **all-in-one**，不是 Core APK；`voxcpm2-core-qcom` 的文案/可选库已经加 v85，但**没有构建/验证过 v85 Core APK**，且其默认多架构依赖不齐全（本机只有 V85 运行库）。如果要走 Core + `.bbpack` 正式架构，需要先补运行库/签名/导入测试。
- 尚未验证：v85 的 prosody companion（`--with-prosody` 未做）、voice cloning（模型支持声明 `require_voice_cloning=true`，但本次只测默认音色）、英文/长文本/低电量/其他 V85 机型。

### 8.4 测试/仓库卫生

- 不要修改自动生成的 `README` `<!-- support:start -->`…`<!-- support:end -->` 块而不更新 `build/release-manifest.json`/`site/releases.js`，否则 `scripts/release_catalog.py --check` 会失败；fork 提示加在块外。
- 本机 `git status` 应干净；`app/android/key.properties`、`app/android/local.properties`、`build/local.toml`、`app/pubspec.lock` 可能被构建工具触碰，提交前检查并还原环境性变化。
- 没有 release 资产：`$BB/release-assets/`、`voxcpm2-v85-accel.zip` 已删除；用户明确取消发布。`D:\codex\outputs\...\bellbird-xiaomi18-v85.patch` 可能落后于最新 git 提交（以仓库 commit 为准；需要时用 `git diff f6d0c62..HEAD --binary` 重生成）。
- 没有上传 APK/模型到 GitHub；不要把 `voxcpm2.qtts`、构建产物、签名私钥、测试 APK 提交进仓库。

---

## 9. 建议的下一步（按优先级）

1. **明确发布策略**：
   - A. 继续只发源码（当前状态）；把已构建 APK 留在本地/D: 输出目录即可。
   - B. 公开发布：至少创建 APK Release（`$BB/artifacts`，需 GitHub 权限/用户授权）并把 `XIAOMI18.md`/README 改成可下载；模型另开 Release（完整 qtts + V85 图），或走 Core + 签名 `.bbpack`。先和用户确认。
2. **若做 Core + `.bbpack`**：生成/配置 Ed25519 信任密钥、构建 Core APK（含 V85 Stub/Skel）、导出 v85 `.bbpack`、登记 `models.json` 与 release manifest、验证 App 内导入、更新站点/README/docs。
3. **后台稳定性**：验证用户当前 HyperOS 设置是否足够长期；若要代码级处理，按 §8.2 做 mediaPlayback FGS，务必真机验证后台 TTS 与 `startForeground` 限制。
4. **扩大测试范围**：voice cloning、prosody、长文本、多句连续系统 TTS、锁屏/切 App、英文；另一台 V85 或重启后首次调用。
5. **把前台验证能力上游化**：将 `--foreground` 逻辑/文档整理进 `scripts/contrib-npu-verify.sh` 或新增 Android 17 说明；否则后续贡献者会误判 CLI 失败。
6. **完善文档/目录**：把 v85 加入 README 自动支持块、`docs/BENCHMARKS.md`、`docs/BUILD_APK*.md`、`docs/CONFIG_ARCHITECTURE.md`、`build/recipes/README.md`、`tools/qnn-locdit-export/README.md`、site 路由；增加 registry→release asset 的一致性测试（当前缺口）。
7. **可选清理**：release/merge 完成后清理测试缓存与本机 deploy key（GitHub → Settings → Deploy keys）；保留签名 keystore 的备份。

---

## 10. 证据与文件索引

### 本机输出目录 `D:\codex\outputs\Bellbird-Xiaomi18\`

| 文件/目录 | 用途 |
| :--- | :--- |
| `Bellbird-v0.4.0-xiaomi18.1-VoxCPM2-FullNPU-v85-arm64.apk` | 已实测 APK（1.53 GiB，SHA 见 §5.2；目前手机上安装的版本） |
| `SHA256SUMS.txt`、`build-receipt.json` | APK 校验/构建回执 |
| `ADAPTATION_REPORT.md` | 面向人类的中文完整报告（偏产品/验证；部分路径/发布描述以当前状态为准） |
| `XIAOMI18.md` | 仓库内用户文档的本地副本 |
| `bellbird-xiaomi18-v85.patch` | 代码补丁（以最新 git 提交为准，见 §8.4） |
| `verification/verify-summary.md/json` | 全 NPU 对照摘要 |
| `verification/cpu.log`、`npu.log` | CLI 性能/分阶段数据 |
| `verification/device-report-app.json/md` | 设备硬件、SoC registry、FastRPC、CPU bench 报告 |
| `verification/text.txt` | 固定测试文本 |
| `verification/system-tts-foreground.log`、`system-tts-asr.txt` | 系统 TTS 成功记录及 ASR 文本 |
| `verification/user-system-tts-BellbirdPerf.log` | 用户实机系统 TTS 的 `BellbirdPerf` 日志 |
| `audio/Xiaomi18-CLI-CPU.wav`、`Xiaomi18-CLI-FullNPU.wav` | 同位对照音频（11.84s） |
| `audio/Xiaomi18-SystemTTS.wav` | 系统 TTS 输出（12.83s，识别一致） |
| `app-home.png` | App 首页截图（NPU 徽标） |
| `logs/` | HAL/Rust/clippy/Flutter/Gradle/Python 日志及 `final-build.log` |

### WSL 缓存里值得保留的

- `$BB/v85-final/`（5 个 V85 图 + manifest，APK 构建源）
- `$BB/voxcpm2.qtts`（完整打包模型）
- `$BB/onnx/`（ONNX 导出源，便于重新编译图）
- `$BB/qnnv85/`、`$BB/qplugin/libvoice_plugin_qnn.so`、`$BB/ort/headers/`
- `$BB/full-plugin/`（测试组合）
- `$BB/artifacts/`（APK + receipt）
- `$BB/fg-final/`（权威验证原始文件）
- `$BB/environment.sh` / `~/.local/share/bellbird-xiaomi18/{environment.sh,build.sh}` 与签名目录

### 相关上游文档

- `docs/BUILD_APK.zh-CN.md`：原项目配置化构建/模型包说明。
- `docs/CONTRIBUTING_NPU.zh-CN.md`、`scripts/contrib-npu-verify.sh`：上游 NPU 验证流程（Android 17 下需按 §8.1 调整）。
- `XIAOMI18.md`：本 fork 的适配/构建说明。
- `README.md` / `README.zh-CN.md`：fork 提示在顶部；支持列表仍是上游自动块。

---

## 11. 极简命令速查

### 在 Windows PowerShell 中调用 WSL

```powershell
# 进入 WSL 项目环境并查看状态
wsl.exe -d Ubuntu-24.04 --exec bash -c 'source ~/.local/share/bellbird-xiaomi18/environment.sh; export PATH="$BB/bin:$PATH"; cd ~/bellbird-xiaomi18; git status; $BB/bin/adb get-state'

# 重新构建（第一次/缓存后按需）
wsl.exe -d Ubuntu-24.04 --exec bash -c 'source ~/.local/share/bellbird-xiaomi18/environment.sh; export PATH="$BB/bin:$PATH"; bash ~/.local/share/bellbird-xiaomi18/build.sh'

# 查看真机上的版本/默认 TTS
wsl.exe -d Ubuntu-24.04 --exec bash -c 'source ~/.local/share/bellbird-xiaomi18/environment.sh; export PATH="$BB/bin:$PATH"; $BB/bin/adb shell "dumpsys package io.bellbird.tts | grep -m1 versionName=; settings get secure tts_default_synth"'

# 推送到 fork（先确认 deploy key 还有效）
wsl.exe -d Ubuntu-24.04 --exec bash -c 'cd ~/bellbird-xiaomi18; git push fork HEAD:main'
```

### 在 WSL 项目环境里

```bash
source ~/.local/share/bellbird-xiaomi18/environment.sh
export PATH="$BB/bin:$PATH"
cd ~/bellbird-xiaomi18

# 查看并校验已构建 APK
ls -lh "$BB/artifacts"
(cd "$BB/artifacts" && sha256sum -c SHA256SUMS.txt)

# 查看本机说明与提交
git log -3 --oneline
ls -lh "$BB/v85-final" "$BB/voxcpm2.qtts"
```

如有需要用户操作的事项（GitHub 授权/删除 deploy key、设置 HyperOS 自启动/后台无限制、决定是否公开发布 APK/模型、决定是否走 Core + `.bbpack`），先明确问用户再行动。
