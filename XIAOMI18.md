# 小米 18（SM8950 / Hexagon V85）适配与性能优化说明

本分支基于上游 `keanji-x/bellbird`（提交 `f6d0c62`），为 **Xiaomi 18（`M261DB` / `venice`，骁龙 8 Elite Gen 6 / `SM8950`，`soc_id=735`，Hexagon V85，Android 17）** 补齐 Full-NPU 支持，并在 **`v0.4.0-xiaomi18.2`（`versionCode=402`）** 解决了听书场景下的卡顿与基准跑分虚高问题。

## 发布产物（Release `v0.4.0-xiaomi18.2`）

下载地址：[GitHub Releases `v0.4.0-xiaomi18.2`](https://github.com/tgcsjk/bellbird-for-XiaoMI18/releases/tag/v0.4.0-xiaomi18.2)

| 文件名 | 大小（字节） | 说明 | SHA-256 |
| :--- | :---: | :--- | :--- |
| `bellbird-v0.4.0-xiaomi18.2-qcom-arm64.apk` | `28,843,398` (`27.5 MiB`) | **Core 轻量主程序 APK（推荐）**，内置 ABI v3 插件与 V85 运行库，信任本 fork 的 Ed25519 `.bbpack` 公钥及上游公钥 | `2a6524d9966bfcca9f3fb9ee4e5443a350bd85d168bfb5144ababdc3494b7596` |
| `bellbird-model-v0.4.0-xiaomi18.2-sd8eliteg6-v85.bbpack` | `1,407,880,468` (`1342.7 MiB`) | **优化版 V85 Full-NPU 模型包**，含 slim `voxcpm2.qtts` + 5 个 V85 子图（`lm_max_seq=256`），Ed25519 签名校验 | `e178e686512d0d5b12665f0fa5503a34c76366bc797fcbb8990946cdfb7e7523` |
| `Bellbird-v0.4.0-xiaomi18.2-VoxCPM2-FullNPU-v85-arm64.apk` | `1,436,722,596` (`1370.2 MiB`) | **All-in-One 一体化 APK（可选）**，单包内嵌优化模型与 V85 图 | `d0894c43316001d0f4fbd2246a606086678e3d9f196fc96569ff3d2abc142630` |
| `SHA256SUMS.txt` | `352` | 上述 3 个产物的联合 SHA-256 校验清单 | — |

- APK 签名证书 SHA-256：`d746bb5d4029975eda6e16d3c9f7dfc1d68ccc07b2766db473809065cfcf3331`（`CN=Bellbird Release`）。
- Fork `.bbpack` Ed25519 公钥：`aa95eedad4b35b622122ca8b5d03d6d09139485ed58684a45641e08af3986885`（私钥仅存本机，未入库；上游公钥 `d80cfa1a...` 同时保留）。

---

## 一、`v0.4.0-xiaomi18.1` → `v0.4.0-xiaomi18.2` 改动总览

### 1. SM8950 / Hexagon V85 基础适配（`4fd4d5e`）
- **SoC 注册表与 HAL**：`crates/voice-hal/soc_registry.toml` 新增 `sm8950`（`soc_ids=[735]`，`qnn_soc_model=113`，`hexagon_arch=85`，`target_tag=qnn:v85`，`status="verified"`）并重新生成 `voice_soc_arches.h`。
- **App 与构建配置**：Android `DeviceModelGuide` / `Diagnostics`、Flutter 模型引导及三语文案支持 `v85`；Manifest 声明 `android.hardware.npu`（`required="false"`）；新增 `build/profiles/voxcpm2-npu-v85.toml`；Core 多架构配置加入 `libQnnHtpV85Stub/Skel.so`。
- **QNN 离线编译**：`compile_htp_offline.py` 对 `v85` 使用 `soc_model=113`（规避 QNN EP 2.9 拒绝数字 `htp_arch` 报错）。

### 2. 听书卡顿与性能跑分优化（`v0.4.0-xiaomi18.2`）
- **修复 App 跑分 RTF 虚高 bug**：`Diagnostics.kt` / `DiagnosticsChannelHandler.kt` 新增 `benchmarkDurationMs(check)`，优先使用 `observation.totalMs`（排除合成结束后额外执行的 `anchor_audit_ms` 与 JNI 清理耗时，避免短音频 RTF 虚高 `~0.4–0.5`）。
- **QNN `QnnHtpShared` 零拷贝共享内存**：`plugins/voice-plugin-qnn/voice_plugin_qnn.cpp` 启用 `enable_htp_shared_memory_allocator=1`、`QnnHtpShared` 分配器与 `rpc_control_latency=100`（支持 `VOICE_QNN_DISABLE_SHMEM` / `VOICE_QNN_RPC_LATENCY` A/B 开关，异常时 fail-open 自动回退）。真机日志确认全部 5 个子图打开 `shmem=on`，RSS 降低 **42–46 MB**。
- **V85 LM 图精简与量化优化**：
  - 将静态 `lm_max_seq` 从 `512` 降至 `256`（每 patch KV I/O 减半）。
  - LM 量化采用 `down_bits=4, v_bits=8, base_float_down=2,27, w8_base_down=1,26`（保留离群层 `L1/L26` 为 INT8、`L2/L27` 为浮点）：离线门控 `base_lm cos=0.9803 / SNR=14.07 dB`、`res_lm cos=0.9881 / SNR=16.20 dB`。
  - 图体积从 `1467.86 MiB` 降至 **`1274.90 MiB`**（**-192.96 MiB / -13.15%**，LM 权重 **-17.5%**）。
  - `LocDiT W4A16`（6 步 Euler SNR `10.13 dB`）与 `LocEnc` 去敏感层 INT8（SNR `19.42 dB`）因未过离线门控而保留原高精度图以确保音质。
- **AudioVAE 双空闲 Perf 核调度**：`pipeline/mod.rs` & `batch.rs` 新增 `select_htp_vocoder_cores`，HTP 卸载下从 `ar_pool` 之后的空闲 Perf 核分配最多 2 核（小米 18 为 `[4, 5]`，不占用 Prime 大核）；`Severe/Critical` 热级自动收缩为 1 核。
- **冷态 Prefill 短脉冲**：`VoxCpmGenerateConfig` 新增 `prefill_perf_hint`（默认 `None`），仅在冷态 `ThermalLevel::None` 且解码挡位为 `Balanced` 时对短 Prefill 给 `Sustained` 脉冲。
- **倍速自适应性能挡位**：`select_stream_perf_hint` 保持 `1.0×`（`<= 1.15×`）在低功耗 `Balanced`；仅冷态（`< Moderate`）且倍速 `> 1.15×` 时自动升至 `Sustained`，发热时一律交由 `PerfHint::from_thermal` 回落。`AccelOffloadConfig::default()` 保持 `PerfHint::Balanced` 不变。
- **CLI 观测增强**：`voice-cli stream-sim` 新增 `VOICE_PRINT_OBS=1` 打印阶段与 5 算子平均耗时。

运行环境：QAIRT / QNN `2.53.0`；离线导出/编译主机 Python `onnxruntime 1.32.0` + `onnxruntime-qnn 2.9.0`；Android APK 内置 `onnxruntime-android-qnn` AAR `1.29.0` + `qnn-runtime 2.53.0` AAR；ONNX IR `10`。

---

## 二、真机实测结果（Xiaomi 18 / `M261DB` / Android 17）

### 1. E2E `synth`（固定中文语料，74 patches / 11.84 s，SenseVoice 盲测）

| 配置 | 挡位 | Prefill (ms) | LM (ms) | LocDiT (ms) | VAE (ms) | TTFA (ms) | Wall (ms) | RTF | 峰值 RSS (MB) | ASR CER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU 基线 | `CpuOnly` | — | — | — | — | 1009.5 | 13084.0 | 1.1050 | 1665.8 | 0.0 |
| `v0.4.0-xiaomi18.1` | `balanced` | 374.9 | 6003.2 | 4547.7 | 2601.4 | 504.2 | 11485.9 | 0.9701 | 887.4 | 0.0 |
| **`v0.4.0-xiaomi18.2`** | `balanced` | 413.4 | **4265.4 (-29%)** | 4459.8 | 2519.0 | 561.2 | **9701.7** | **0.8194** | **793.4 (-94 MB)** | **0.0** |
| `v0.4.0-xiaomi18.1` | `sustained` | 321.4 | 4644.6 | 2697.9 | 2796.1 | 420.0 | 8056.2 | 0.6804 | 887.4 | 0.0 |
| **`v0.4.0-xiaomi18.2`** | `sustained` | **282.6** | **2891.9 (-38%)** | 2594.2 | 2124.5 | **388.3** | **6128.1** | **0.5176** | **793.5 (-94 MB)** | **0.0** |

### 2. 流式 `stream-sim --native-rate --accel-policy full`（round 2 命中 KV 缓存，默认 `--accel-perf balanced`）

| 配置 | 倍速 | 实际挡位 | 音频 (s) | 耗时 (s) | RTF | TTFA (ms) | 断流 | Prefill (ms) | LM/p (ms) | DiT/p (ms) | VAE/p (ms) | RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.4.0-xiaomi18.1` | 1.0× | `balanced` | 26.52 | 24.05 | 0.9071 | 528.1 | 1 (31 ms) | 1373.7 | 70.34 | 58.99 | 72.28 | 753.0 |
| **`v0.4.0-xiaomi18.2`** | 1.0× | `balanced` | 29.77 | 22.14 | **0.7436** | **373.6** | **0** | 1092.9 | **47.83 (-32%)** | 58.77 | **48.68 (-33%)** | **707.4** |
| `v0.4.0-xiaomi18.1` | 1.5× | `balanced` | 17.22 | 24.15 | 1.4027 | 520.3 | 113 (6526 ms) | 1366.9 | 70.42 | 59.51 | 73.28 | 752.7 |
| **`v0.4.0-xiaomi18.2`** | 1.5× | **自动 `sustained`** | 19.25 | 14.23 | **0.7391** | **316.9** | **0** | **870.7** | **32.47 (-54%)** | **35.27** | **45.87 (-37%)** | **709.7** |

### 3. 正式 App（`io.bellbird.tts` `v0.4.0-xiaomi18.2`）系统 TTS 实测
- `BellbirdQnn`：5 个子图全部打印 `opened ... on qnn-htp-v85 (shmem=on, rpc_lat=100)`。
- `BellbirdPerf`：`kv_max_seq=256`；第 2 句 `ref_iso_kv_hit` 实现 `prefill_ms=182.98`（原 `337`）、`lm_ms=43.93/p`（原 `71.2`）、`locdit_ms=56.15/p`（原 `62.1`）、`audiovae=33.17/p`（原 `53.1`）。
- 48 kHz `12.89 s` 音频总耗时 `5.536 s`（`RTF 0.429`），SenseVoice 盲测 `raw_cer=0.0`、`pinyin_ser=0.0`、`clips=0`。

---

## 三、安装与使用

### 方式一：Core 轻量 APK + `.bbpack` 模型包（推荐）
后续升级 App 只需重装 ~27.5 MiB 的 Core APK，无需重复下载 1.3 GiB 模型：
1. 安装 `bellbird-v0.4.0-xiaomi18.2-qcom-arm64.apk`。
2. 下载 `bellbird-model-v0.4.0-xiaomi18.2-sd8eliteg6-v85.bbpack` 到手机本地存储。
3. 打开 Bellbird，在模型页选择 **本地文件夹导入** 并选中 `.bbpack` 文件。
4. 等待验签（Ed25519）与加载完成，首页右上角显示 **NPU**。
5. 点击「设为手机朗读引擎」，或在系统「文字转语音」设置中选择 **Bellbird**。

### 方式二：All-in-One 一体化 APK
直接安装 `Bellbird-v0.4.0-xiaomi18.2-VoxCPM2-FullNPU-v85-arm64.apk`，首次打开等待约 9–20 秒解压加载即可。

### HyperOS 后台防冻结设置（必看）
请在「应用信息 → Bellbird」中：
1. 开启 **自启动**；
2. 将 **省电策略 / 后台运行** 设为 **无限制**。

否则切到阅读器后台朗读数秒后，HyperOS `PowerKeeper` 可能冻结 `io.bellbird.tts` 进程（logcat 可见 `freezeUid SUCCESS ... reason=tobg`）。

---

## 四、从源码复现构建

```bash
# 1. 导出优化版 LM (max_seq=256, down=4, v=8, base_float_down=2,27, w8_base_down=1,26)
for seq in 1 16; do
  python3 -u tools/qnn-locdit-export/export_real_lm.py     --seq-len "$seq" --max-seq 256 --down-bits 4 --v-bits 8     --base-float-down 2,27 --w8-base-down 1,26     --hf-dir /path/to/hf --out-dir /path/to/onnx-opt     --calib-npz /path/to/onnx/_calib_v2_cache.npz
done

# 2. 编译 V85 HTP 上下文图（LocDiT/LocEnc 保留高精度图）
python3 -u tools/qnn-locdit-export/compile_htp_offline.py   --arch v85 --in-dir /path/to/onnx-opt --out-dir /path/to/v85-opt   --model-fp 5215db957d467e2a77190db37ea61783

# 3. 构建 Core 轻量 APK
python3 scripts/build-apk.py   --profile voxcpm2-core-qcom --mode core --release-naming   --runtime-libs-dir /path/to/qnn-v85   --ort-headers-dir /path/to/ort-headers   --version v0.4.0-xiaomi18.2 --build-number 402   --out-dir dist/release/core

# 4. 打包并签名 V85 .bbpack 模型包
python3 scripts/bbpack.py keygen --private-key bbpack.pem --public-key-out bbpack.pub
python3 scripts/build-apk.py   --profile voxcpm2-npu-v85 --mode bbpack --release-naming   --model /path/to/voxcpm2.qtts --graph-dir /path/to/v85-opt   --bbpack-signing-key bbpack.pem   --version v0.4.0-xiaomi18.2 --build-number 402   --out-dir dist/release/bbpack

# 5. （可选）构建 All-in-One 一体化 APK
python3 scripts/build-apk.py   --profile voxcpm2-npu-v85 --mode all-in-one   --model /path/to/voxcpm2.qtts --graph-dir /path/to/v85-opt   --runtime-libs-dir /path/to/qnn-v85   --ort-headers-dir /path/to/ort-headers   --version v0.4.0-xiaomi18.2 --build-number 402   --out-dir dist/release/all-in-one
```

*(本仓库不分发高通专有运行库，也不附带签名私钥。Android 17 下直接从 `adb shell` 运行 NPU CLI 会被系统调度拒绝，请在前台 App 或正式安装 APK 中测试。)*

---

## 五、自动化测试与审计

- C++ `test_cache_identity`：**ALL PASSED**
- Rust `cargo test -p voice-hal --features device-probe`：**90 passed**
- Rust `cargo test --workspace` & `cargo clippy --workspace --all-targets -- -D warnings`：**全部通过且零警告**
- Python `pytest`（打包/导出/编译/发布/验证）：**173 passed**
- Android Gradle（`ModelBenchmarkTest` / `DiagnosticsTest` / `DeviceModelGuideTest` / `Ed25519VerifierTest`）：**BUILD SUCCESSFUL**
- Flutter `flutter test --no-pub`：**149 passed**
- 一致性检查：`gen_soc_arches_header.py --check`、`release_catalog.py --check`、`git diff --check`：**clean**
- `verify-plugin` & `apksigner verify` & `bbpack.py verify`：**PASS**（ELF64 AArch64，16 KB 对齐，6 个 ABI v3 符号齐全，Ed25519 验签通过）

---

## 六、AI 协作模型说明

本分支的小米 18 适配、根因定位、零拷贝共享内存实现、图优化、性能回归验证与文档编写由以下 AI 模型协作完成：

- **Google Antigravity（Orchestrator）**
  - 规划模型：**Gemini 4 Neon (XHigh)**（`gemini-4-neon-xhigh`）
  - 执行与子代理模型：**Gemini Helium (High)**（`gemini-helium-high`）
- **GPT-6.3 Astra**
- **DeepSeek-V4.1 Flash**
