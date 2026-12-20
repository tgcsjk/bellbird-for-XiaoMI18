// Native Qualcomm QNN HTP Accelerator Plugin for Bellbird Voice Engine (ABI v3).
// Implements the 6-function versioned C-ABI declared in `voice_accel_plugin.h`
// using ONNX Runtime QNN EP with strict `session.disable_cpu_ep_fallback = 1`.
//
// Model-agnostic data-driven subgraph executor with two modes derived purely
// from reflected ONNX graph I/O:
//   1. ExecMode::Stateless   (any static float32 graph without "k_in_0")
//   2. ExecMode::KvStateful  (KV-cache autoregressive shard with "k_in_0..L-1")

#include "voice_accel_plugin.h"
#include "voice_soc_arches.h"
#include "cache_identity.h"
#include "graph_plan.h"

#include <onnxruntime_cxx_api.h>
#include <onnxruntime_run_options_config_keys.h>

#include <sys/stat.h>
#include <unistd.h>

#ifdef __ANDROID__
#include <android/log.h>
#define VOICE_QNN_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "BellbirdQnn", __VA_ARGS__)
#define VOICE_QNN_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "BellbirdQnn", __VA_ARGS__)
#else
#define VOICE_QNN_LOGI(...) ((void)0)
#define VOICE_QNN_LOGW(...) ((void)0)
#endif

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define VOICE_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define VOICE_PLUGIN_EXPORT
#endif

namespace {

constexpr size_t kDefaultLmMaxSeq = 256;
constexpr size_t kMinLmMaxSeq = 64;
constexpr size_t kMaxLmMaxSeq = 4096;
constexpr float  kLmMaskNeg = -100.0f;
constexpr uint32_t kMaxBatch = 4u;

static_assert(VOICE_PERF_BURST == 0u && VOICE_PERF_SUSTAINED == 1u &&
                  VOICE_PERF_BALANCED == 2u && VOICE_PERF_ECO == 3u,
              "VOICE_PERF_* enum values must match run_opts_by_perf indices 0..3");

constexpr size_t kLastErrorCap = 512;
thread_local char g_last_error[kLastErrorCap] = "";

void set_global_error_cstr(const char* msg) noexcept {
    std::snprintf(g_last_error, kLastErrorCap, "%s", msg ? msg : "");
}

void set_global_error(const std::string& msg) noexcept {
    set_global_error_cstr(msg.c_str());
}

bool file_readable(const std::string& path) {
    return voice_qnn::file_readable_regular(path);
}

bool file_nonempty(const std::string& path) {
    struct stat st {};
    int fd = voice_qnn::open_regular_nofollow(path, &st);
    if (fd < 0) return false;
    ::close(fd);
    return st.st_size > 0;
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

// Qualcomm's closed-source FastRPC stub (`libcdsprpc.so`) requires `ADSP_LIBRARY_PATH` to locate
// remote Hexagon Skel libraries. Pin the first successfully configured `runtime_dir` once per
// process, verify `setenv` succeeds, and reject conflicting directories rather than mutating
// process-global environment variables repeatedly.
bool configure_adsp_env(const std::string& runtime_dir, std::string* err_out) {
    static std::mutex mu;
    static std::string configured_dir;
    std::lock_guard<std::mutex> lock(mu);
    if (!configured_dir.empty()) {
        if (configured_dir == runtime_dir) {
            return true;
        }
        if (err_out) {
            *err_out = "ADSP_LIBRARY_PATH already pinned to '" + configured_dir +
                       "'; refusing conflicting runtime_dir '" + runtime_dir + "'";
        }
        return false;
    }
    std::string adsp = runtime_dir;
    adsp += ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
    if (::setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 1) != 0) {
        if (err_out) {
            *err_out = "setenv(ADSP_LIBRARY_PATH) failed for runtime_dir '" + runtime_dir + "'";
        }
        return false;
    }
    configured_dir = runtime_dir;
    return true;
}

bool is_known_hexagon_arch(uint16_t arch) {
    return voice_qnn_is_known_hexagon_arch(arch);
}

bool has_htp_arch_libs(const std::string& runtime_dir, uint16_t arch) {
    char stub[64];
    char skel[64];
    std::snprintf(stub, sizeof(stub), "libQnnHtpV%uStub.so", static_cast<unsigned>(arch));
    std::snprintf(skel, sizeof(skel), "libQnnHtpV%uSkel.so", static_cast<unsigned>(arch));
    return file_readable(join_path(runtime_dir, stub)) && file_readable(join_path(runtime_dir, skel));
}

// Hardware identification is owned exclusively by Rust HAL (`voice-hal`), which passes the
// authoritative target_tag ("qnn:vNN") explicitly via ABI v3. Never infer or upgrade
// to a newer chip from packaged Stub/Skel filenames or environment variables.
bool parse_qnn_target_tag(const char* target_tag, uint16_t* out_arch) {
    if (target_tag == nullptr) return false;
    const size_t len = ::strnlen(target_tag, 32);
    if (len < 6 || len >= 32) return false;
    if (std::strncmp(target_tag, "qnn:v", 5) != 0) return false;
    if (target_tag[5] < '1' || target_tag[5] > '9') return false;
    uint32_t val = 0;
    for (size_t i = 5; i < len; ++i) {
        const char ch = target_tag[i];
        if (ch < '0' || ch > '9') return false;
        val = val * 10u + static_cast<uint32_t>(ch - '0');
        if (val > 65535u) return false;
    }
    *out_arch = static_cast<uint16_t>(val);
    return true;
}

uint16_t validate_requested_htp_arch(
    const std::string& runtime_dir,
    const char* requested_target_tag,
    std::string* err_out
) {
    uint16_t target_arch = 0;
    if (!parse_qnn_target_tag(requested_target_tag, &target_arch)) {
        if (err_out) {
            *err_out = "requested_target_tag must be an authoritative 'qnn:vNN' tag; refusing self-probe";
        }
        return 0;
    }
    if (!is_known_hexagon_arch(target_arch)) {
        if (err_out) {
            *err_out = "unsupported Hexagon arch v" + std::to_string(static_cast<unsigned>(target_arch));
        }
        return 0;
    }
    if (!has_htp_arch_libs(runtime_dir, target_arch)) {
        if (err_out) {
            *err_out = "missing libQnnHtpV" + std::to_string(static_cast<unsigned>(target_arch)) +
                       "{Stub,Skel}.so in runtime_dir: " + runtime_dir;
        }
        return 0;
    }
    return target_arch;
}

// Resolves QNN HTP performance mode string strictly from `perf_hint`; returns nullptr if unknown.
const char* resolve_perf_mode(uint32_t perf_hint) {
    switch (perf_hint) {
        case VOICE_PERF_BURST:
            return "burst";
        case VOICE_PERF_SUSTAINED:
            return "sustained_high_performance";
        case VOICE_PERF_BALANCED:
            return "balanced";
        case VOICE_PERF_ECO:
            return "low_balanced";
        default:
            return nullptr;
    }
}

Ort::Env& get_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "voice_plugin_qnn");
    return env;
}

struct QnnRuntimeEnv {
    bool disable_shmem = false;
    std::string rpc_latency = "100";  // empty means omit rpc_control_latency
    std::string rpc_latency_log = "100";
};

// Read per-open A/B tuning knobs once on session open.
QnnRuntimeEnv read_qnn_runtime_env() {
    QnnRuntimeEnv cfg;
    const char* dis = std::getenv("VOICE_QNN_DISABLE_SHMEM");
    if (dis != nullptr && std::strcmp(dis, "1") == 0) {
        cfg.disable_shmem = true;
    }
    const char* rpc = std::getenv("VOICE_QNN_RPC_LATENCY");
    if (rpc != nullptr && rpc[0] != '\0') {
        if (std::strcmp(rpc, "0") == 0 || std::strcmp(rpc, "off") == 0) {
            cfg.rpc_latency.clear();
            cfg.rpc_latency_log = rpc;
        } else {
            cfg.rpc_latency = rpc;
            cfg.rpc_latency_log = rpc;
        }
    }
    return cfg;
}

// Move-only RAII float32 buffer backed by either an ORT allocator (e.g. QnnHtpShared
// zero-copy FastRPC memory) or a standard CPU std::vector<float> fallback.
// When backed by shared memory, `alloc_` is non-owning and MUST outlive this FloatBuf.
class FloatBuf {
public:
    FloatBuf() noexcept = default;
    ~FloatBuf() noexcept { reset(); }

    FloatBuf(const FloatBuf&) = delete;
    FloatBuf& operator=(const FloatBuf&) = delete;

    FloatBuf(FloatBuf&& other) noexcept
        : fallback_(std::move(other.fallback_)),
          alloc_(other.alloc_),
          shared_ptr_(other.shared_ptr_),
          len_(other.len_) {
        other.alloc_ = nullptr;
        other.shared_ptr_ = nullptr;
        other.len_ = 0;
    }

    FloatBuf& operator=(FloatBuf&& other) noexcept {
        if (this != &other) {
            reset();
            fallback_ = std::move(other.fallback_);
            alloc_ = other.alloc_;
            shared_ptr_ = other.shared_ptr_;
            len_ = other.len_;
            other.alloc_ = nullptr;
            other.shared_ptr_ = nullptr;
            other.len_ = 0;
        }
        return *this;
    }

    bool try_assign_shared(OrtAllocator* alloc, size_t count, float fill_value) noexcept {
        reset();
        if (alloc == nullptr) return false;
        if (count == 0) return true;
        if (count > std::numeric_limits<size_t>::max() / sizeof(float)) return false;
        void* raw = nullptr;
        OrtStatus* st = Ort::GetApi().AllocatorAlloc(alloc, count * sizeof(float), &raw);
        if (st != nullptr) {
            Ort::GetApi().ReleaseStatus(st);
            return false;
        }
        if (raw == nullptr) return false;
        alloc_ = alloc;
        shared_ptr_ = static_cast<float*>(raw);
        len_ = count;
        if (fill_value == 0.0f) {
            std::memset(shared_ptr_, 0, count * sizeof(float));
        } else {
            std::fill_n(shared_ptr_, count, fill_value);
        }
        return true;
    }

    void assign_cpu(size_t count, float fill_value) {
        reset();
        fallback_.assign(count, fill_value);
        len_ = count;
    }

    void clear() noexcept { reset(); }

    void reset() noexcept {
        if (shared_ptr_ != nullptr) {
            if (alloc_ != nullptr) {
                OrtStatus* st = Ort::GetApi().AllocatorFree(alloc_, shared_ptr_);
                if (st != nullptr) {
                    Ort::GetApi().ReleaseStatus(st);
                }
            }
            shared_ptr_ = nullptr;
        }
        alloc_ = nullptr;
        std::vector<float>().swap(fallback_);
        len_ = 0;
    }

    float* data() noexcept { return shared_ptr_ != nullptr ? shared_ptr_ : fallback_.data(); }
    const float* data() const noexcept { return shared_ptr_ != nullptr ? shared_ptr_ : fallback_.data(); }
    size_t size() const noexcept { return shared_ptr_ != nullptr ? len_ : fallback_.size(); }
    bool empty() const noexcept { return size() == 0; }
    bool is_shared() const noexcept { return shared_ptr_ != nullptr; }

    float& operator[](size_t i) noexcept { return data()[i]; }
    const float& operator[](size_t i) const noexcept { return data()[i]; }

    float* begin() noexcept { return data(); }
    float* end() noexcept { return data() + size(); }
    const float* begin() const noexcept { return data(); }
    const float* end() const noexcept { return data() + size(); }

private:
    std::vector<float> fallback_;
    OrtAllocator* alloc_ = nullptr;
    float* shared_ptr_ = nullptr;
    size_t len_ = 0;
};

bool all_finite(const float* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

void reflect_session_io(
    Ort::Session&                        session,
    std::vector<voice_qnn::TensorDesc>*  out_inputs,
    std::vector<voice_qnn::TensorDesc>*  out_outputs
) {
    Ort::AllocatorWithDefaultOptions alloc;
    const size_t n_in = session.GetInputCount();
    out_inputs->clear();
    out_inputs->reserve(n_in);
    for (size_t i = 0; i < n_in; ++i) {
        voice_qnn::TensorDesc desc;
        auto name_alloc = session.GetInputNameAllocated(i, alloc);
        desc.name = name_alloc.get();
        const auto type_info = session.GetInputTypeInfo(i);
        desc.is_tensor = (type_info.GetONNXType() == ONNX_TYPE_TENSOR);
        if (desc.is_tensor) {
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            desc.is_float32 = (tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            desc.shape = tensor_info.GetShape();
        }
        out_inputs->push_back(std::move(desc));
    }

    const size_t n_out = session.GetOutputCount();
    out_outputs->clear();
    out_outputs->reserve(n_out);
    for (size_t i = 0; i < n_out; ++i) {
        voice_qnn::TensorDesc desc;
        auto name_alloc = session.GetOutputNameAllocated(i, alloc);
        desc.name = name_alloc.get();
        const auto type_info = session.GetOutputTypeInfo(i);
        desc.is_tensor = (type_info.GetONNXType() == ONNX_TYPE_TENSOR);
        if (desc.is_tensor) {
            const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            desc.is_float32 = (tensor_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            desc.shape = tensor_info.GetShape();
        }
        out_outputs->push_back(std::move(desc));
    }
}

struct LmIoBindingTarget {
    FloatBuf*                        x_in_buf = nullptr;
    FloatBuf*                        x_out_buf = nullptr;
    FloatBuf*                        mask_buf = nullptr;
    FloatBuf*                        cos_buf = nullptr;
    FloatBuf*                        sin_buf = nullptr;
    std::vector<FloatBuf>*           k_in_bufs = nullptr;
    std::vector<FloatBuf>*           v_in_bufs = nullptr;
    std::vector<FloatBuf>*           k_out_bufs = nullptr;
    std::vector<FloatBuf>*           v_out_bufs = nullptr;
    std::vector<std::string>*        in_name_strs = nullptr;
    std::vector<const char*>*        in_names = nullptr;
    std::vector<Ort::Value>*         in_tensors = nullptr;
    std::vector<std::string>*        out_name_strs = nullptr;
    std::vector<const char*>*        out_names = nullptr;
    std::vector<Ort::Value>*         out_tensors = nullptr;
};

// Bind pre-allocated buffers to Ort::Value tensors using I/O descriptors
// already reflected and validated by `voice_qnn::infer_kv_spec`.
bool bind_kv_session_io(
    const std::vector<voice_qnn::TensorDesc>& in_descs,
    const std::vector<voice_qnn::TensorDesc>& out_descs,
    const OrtMemoryInfo*                      mem_info,
    const std::string&                        sg,
    const char*                               label,
    const voice_qnn::KvSpec&                  spec,
    const LmIoBindingTarget&                  target,
    std::string*                              err_out
) {
    const uint32_t layers = spec.layers;
    const bool has_rope = spec.has_rope;

    const std::array<int64_t, 3> shape_x{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.hidden_dim)};
    const std::array<int64_t, 4> shape_mask{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.max_seq + spec.seq_len)};
    const std::array<int64_t, 4> shape_rope{
        static_cast<int64_t>(spec.batch),
        1,
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};
    const std::array<int64_t, 4> shape_kv_in{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.max_seq),
        static_cast<int64_t>(spec.head_dim)};
    const std::array<int64_t, 4> shape_kv_out{
        static_cast<int64_t>(spec.batch),
        static_cast<int64_t>(spec.kv_heads),
        static_cast<int64_t>(spec.seq_len),
        static_cast<int64_t>(spec.head_dim)};

    target.in_tensors->clear();
    target.in_names->clear();
    target.in_name_strs->clear();
    target.out_tensors->clear();
    target.out_names->clear();
    target.out_name_strs->clear();

    target.in_name_strs->reserve(in_descs.size());
    target.in_tensors->reserve(in_descs.size());
    for (const auto& desc : in_descs) {
        const std::string& name = desc.name;
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;

        if (name == "x_in") {
            ptr = target.x_in_buf->data();
            len = target.x_in_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (name == "attn_mask") {
            ptr = target.mask_buf->data();
            len = target.mask_buf->size();
            dims_ptr = shape_mask.data();
            rank = shape_mask.size();
        } else if (has_rope && name == "cos_t") {
            ptr = target.cos_buf->data();
            len = target.cos_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (has_rope && name == "sin_t") {
            ptr = target.sin_buf->data();
            len = target.sin_buf->size();
            dims_ptr = shape_rope.data();
            rank = shape_rope.size();
        } else if (voice_qnn::parse_layer_index(name, "k_in_", layers, &li)) {
            ptr = (*target.k_in_bufs)[li].data();
            len = (*target.k_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        } else if (voice_qnn::parse_layer_index(name, "v_in_", layers, &li)) {
            ptr = (*target.v_in_bufs)[li].data();
            len = (*target.v_in_bufs)[li].size();
            dims_ptr = shape_kv_in.data();
            rank = shape_kv_in.size();
        }

        if (ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(
                desc.is_tensor, desc.is_float32, desc.shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): failed binding " + label +
                           " input '" + name + "'";
            }
            return false;
        }
        target.in_name_strs->push_back(name);
        target.in_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.in_names->reserve(in_descs.size());
    for (const auto& s : *target.in_name_strs) {
        target.in_names->push_back(s.c_str());
    }

    target.out_name_strs->reserve(out_descs.size());
    target.out_tensors->reserve(out_descs.size());
    for (const auto& desc : out_descs) {
        const std::string& name = desc.name;
        float* ptr = nullptr;
        const int64_t* dims_ptr = nullptr;
        size_t rank = 0;
        size_t len = 0;
        uint32_t li = 0u;

        if (name == "x_out") {
            ptr = target.x_out_buf->data();
            len = target.x_out_buf->size();
            dims_ptr = shape_x.data();
            rank = shape_x.size();
        } else if (voice_qnn::parse_layer_index(name, "k_out_", layers, &li)) {
            ptr = (*target.k_out_bufs)[li].data();
            len = (*target.k_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        } else if (voice_qnn::parse_layer_index(name, "v_out_", layers, &li)) {
            ptr = (*target.v_out_bufs)[li].data();
            len = (*target.v_out_bufs)[li].size();
            dims_ptr = shape_kv_out.data();
            rank = shape_kv_out.size();
        }

        if (ptr == nullptr ||
            !voice_qnn::validate_tensor_spec(
                desc.is_tensor, desc.is_float32, desc.shape, dims_ptr, rank, len)) {
            if (err_out != nullptr) {
                *err_out = "voice_accel_open_v3(" + sg + "): failed binding " + label +
                           " output '" + name + "'";
            }
            return false;
        }
        target.out_name_strs->push_back(name);
        target.out_tensors->push_back(Ort::Value::CreateTensor<float>(
            mem_info, ptr, len, dims_ptr, rank));
    }
    target.out_names->reserve(out_descs.size());
    for (const auto& s : *target.out_name_strs) {
        target.out_names->push_back(s.c_str());
    }

    return true;
}

struct BatchDecode {
    std::unique_ptr<Ort::Session> session;
    uint32_t last_perf_hint = 0u;
    std::array<size_t, 4> positions{};
    FloatBuf lm_x_in_buf;
    FloatBuf lm_x_out_buf;
    FloatBuf lm_mask_buf;
    FloatBuf lm_cos_buf;
    FloatBuf lm_sin_buf;
    std::vector<FloatBuf> lm_k_in_bufs;
    std::vector<FloatBuf> lm_v_in_bufs;
    std::vector<FloatBuf> lm_k_out_bufs;
    std::vector<FloatBuf> lm_v_out_bufs;
    std::vector<std::string> lm_in_name_strs;
    std::vector<std::string> lm_out_name_strs;
    std::vector<const char*> lm_in_names;
    std::vector<const char*> lm_out_names;
    std::vector<Ort::Value> lm_in_tensors;
    std::vector<Ort::Value> lm_out_tensors;
};

struct QnnPluginHandle {
    voice_qnn::ExecMode mode = voice_qnn::ExecMode::Stateless;
    uint32_t static_batch = 1u;
    std::string subgraph_id;
    std::string runtime_dir;
    std::string model_path;
    char last_error[kLastErrorCap] = "";
    uint16_t hexagon_arch = 0;
    std::mutex run_mu;

    // Declaration order matches reverse teardown order as a backstop to `~QnnPluginHandle()`:
    // sessions -> shared_alloc/shared_mem_info -> buffers -> Ort::Value tensors.
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info{nullptr};
    Ort::MemoryInfo shared_mem_info{nullptr};
    Ort::Allocator shared_alloc{nullptr};
    uint32_t initial_perf_hint = 0u;
    uint32_t session_last_perf_hint = 0u;
    uint32_t pf16_last_perf_hint = 0u;
    Ort::RunOptions default_run_opts{nullptr};
    std::array<Ort::RunOptions, 4> run_opts_by_perf{
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
        Ort::RunOptions{nullptr},
    };

    // Generic stateless execution plan + pre-allocated scratch buffers
    // (zero heap allocation in voice_accel_run_v3!)
    voice_qnn::StatelessPlan stateless_plan;
    std::vector<FloatBuf> stateless_in_bufs;
    std::vector<FloatBuf> stateless_out_bufs;
    std::vector<const char*> stateless_in_names;
    std::vector<const char*> stateless_out_names;
    std::vector<Ort::Value> stateless_in_tensors;
    std::vector<Ort::Value> stateless_out_tensors;
    std::vector<uint32_t> scratch_in_map;
    std::vector<uint32_t> scratch_out_map;
    std::vector<size_t> scratch_in_copy;
    std::vector<size_t> scratch_out_copy;

    // Generic static-KV shard spec + pre-allocated buffers
    // (zero heap allocation & zero KV FFI copy in run!)
    voice_qnn::KvSpec kv;
    size_t kv_prefill_chunk = 0u;
    uint32_t lm_kv_valid_len = 0u;
    uint32_t lm_kv_dirty_len = 0u;
    FloatBuf lm_x_in_buf;
    FloatBuf lm_x_out_buf;
    FloatBuf lm_mask_buf;
    FloatBuf lm_cos_buf;
    FloatBuf lm_sin_buf;
    std::vector<FloatBuf> lm_k_in_bufs;
    std::vector<FloatBuf> lm_v_in_bufs;
    std::vector<FloatBuf> lm_k_out_bufs;
    std::vector<FloatBuf> lm_v_out_bufs;
    std::vector<std::string> lm_in_name_strs;
    std::vector<std::string> lm_out_name_strs;
    std::vector<const char*> lm_in_names;
    std::vector<const char*> lm_out_names;
    std::vector<Ort::Value> lm_in_tensors;
    std::vector<Ort::Value> lm_out_tensors;

    // Optional weight-shared chunked prefill & batch-decode sessions
    // (share KV buffers & HTP weights with `session`).
    std::unique_ptr<BatchDecode> b4;
    std::unique_ptr<Ort::Session> lm_pf16_session;
    FloatBuf lm_pf16_x_in_buf;
    FloatBuf lm_pf16_x_out_buf;
    FloatBuf lm_pf16_mask_buf;
    FloatBuf lm_pf16_cos_buf;
    FloatBuf lm_pf16_sin_buf;
    std::vector<FloatBuf> lm_pf16_k_out_bufs;
    std::vector<FloatBuf> lm_pf16_v_out_bufs;
    std::vector<std::string> lm_pf16_in_name_strs;
    std::vector<std::string> lm_pf16_out_name_strs;
    std::vector<const char*> lm_pf16_in_names;
    std::vector<const char*> lm_pf16_out_names;
    std::vector<Ort::Value> lm_pf16_in_tensors;
    std::vector<Ort::Value> lm_pf16_out_tensors;

    ~QnnPluginHandle() noexcept {
        // Strict teardown order:
        // 1. Ort::Value vectors
        lm_pf16_in_tensors.clear();
        lm_pf16_out_tensors.clear();
        if (b4) {
            b4->lm_in_tensors.clear();
            b4->lm_out_tensors.clear();
        }
        lm_in_tensors.clear();
        lm_out_tensors.clear();
        stateless_in_tensors.clear();
        stateless_out_tensors.clear();

        // 2. FloatBuf buffers (before shared_alloc is released)
        lm_pf16_k_out_bufs.clear();
        lm_pf16_v_out_bufs.clear();
        lm_pf16_x_in_buf.clear();
        lm_pf16_x_out_buf.clear();
        lm_pf16_mask_buf.clear();
        lm_pf16_cos_buf.clear();
        lm_pf16_sin_buf.clear();
        if (b4) {
            b4->lm_k_in_bufs.clear();
            b4->lm_v_in_bufs.clear();
            b4->lm_k_out_bufs.clear();
            b4->lm_v_out_bufs.clear();
            b4->lm_x_in_buf.clear();
            b4->lm_x_out_buf.clear();
            b4->lm_mask_buf.clear();
            b4->lm_cos_buf.clear();
            b4->lm_sin_buf.clear();
        }
        lm_k_in_bufs.clear();
        lm_v_in_bufs.clear();
        lm_k_out_bufs.clear();
        lm_v_out_bufs.clear();
        lm_x_in_buf.clear();
        lm_x_out_buf.clear();
        lm_mask_buf.clear();
        lm_cos_buf.clear();
        lm_sin_buf.clear();
        stateless_in_bufs.clear();
        stateless_out_bufs.clear();

        // 3. Shared allocator & MemoryInfo (while primary session is still alive)
        shared_alloc = Ort::Allocator{nullptr};
        shared_mem_info = Ort::MemoryInfo{nullptr};

        // 4. Sessions in LIFO creation order
        b4.reset();
        lm_pf16_session.reset();
        session.reset();
    }
};

void clear_lm_pf16_state(QnnPluginHandle* h) {
    h->kv_prefill_chunk = 0u;
    h->lm_pf16_in_tensors.clear();
    h->lm_pf16_out_tensors.clear();
    h->lm_pf16_in_names.clear();
    h->lm_pf16_out_names.clear();
    h->lm_pf16_in_name_strs.clear();
    h->lm_pf16_out_name_strs.clear();
    h->lm_pf16_k_out_bufs.clear();
    h->lm_pf16_v_out_bufs.clear();
    h->lm_pf16_x_in_buf.clear();
    h->lm_pf16_x_out_buf.clear();
    h->lm_pf16_mask_buf.clear();
    h->lm_pf16_cos_buf.clear();
    h->lm_pf16_sin_buf.clear();
    h->lm_pf16_session.reset();
}

int32_t set_handle_error_cstr(QnnPluginHandle* h, int32_t code, const char* msg) noexcept {
    const char* safe = msg ? msg : "";
    VOICE_QNN_LOGW("%s", safe);
    if (h != nullptr) {
        std::snprintf(h->last_error, kLastErrorCap, "%s", safe);
    }
    set_global_error_cstr(safe);
    return code;
}

int32_t set_handle_error(QnnPluginHandle* h, int32_t code, const std::string& msg) noexcept {
    return set_handle_error_cstr(h, code, msg.c_str());
}

int32_t probe_internal(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info,
    std::string*    err_out
) {
    if (runtime_dir == nullptr || runtime_dir[0] == '\0' || out_info == nullptr) {
        if (err_out) *err_out = "voice_accel_probe_v3: invalid NULL/empty argument";
        return VOICE_ACCEL_ERR_INVALID;
    }

    std::memset(out_info, 0, sizeof(*out_info));
    const std::string rdir(runtime_dir);

    if (!file_readable(join_path(rdir, "libQnnHtp.so"))) {
        if (err_out) *err_out = "missing libQnnHtp.so in runtime_dir: " + rdir;
        return VOICE_ACCEL_ERR_UNSUP;
    }
    if (!file_readable(join_path(rdir, "libQnnSystem.so"))) {
        if (err_out) *err_out = "missing libQnnSystem.so in runtime_dir: " + rdir;
        return VOICE_ACCEL_ERR_UNSUP;
    }

    const uint16_t arch = validate_requested_htp_arch(rdir, requested_target_tag, err_out);
    if (arch == 0) {
        return VOICE_ACCEL_ERR_UNSUP;
    }

    const bool fast_rpc_ok = (::access("/dev/adsprpc-smd", R_OK) == 0) ||
                             (::access("/dev/fastrpc-cdsp", R_OK) == 0) ||
                             (::access("/dev/fastrpc-cdsp-secure", R_OK) == 0);
    if (!fast_rpc_ok) {
        if (err_out) *err_out = "FastRPC node (/dev/adsprpc-smd or /dev/fastrpc-cdsp) is not accessible (R) on this device";
        return VOICE_ACCEL_ERR_UNSUP;
    }

    uint32_t flags = VOICE_ACCEL_FLAG_BALANCED;
    if (file_readable(join_path(rdir, "libQnnHtpPrepare.so"))) {
        flags |= VOICE_ACCEL_FLAG_PREPARE;
    }
    if (voice_qnn_arch_supports_native_w4a16(arch)) {
        flags |= VOICE_ACCEL_FLAG_NATIVE_W4A16;
    }

    out_info->abi_version = VOICE_ACCEL_ABI_VERSION;
    out_info->max_batch = kMaxBatch;
    out_info->flags = flags;
    out_info->reserved = 0u;
    std::snprintf(out_info->backend_id, sizeof(out_info->backend_id), "qnn");
    std::snprintf(out_info->target_tag, sizeof(out_info->target_tag),
                  "qnn:v%u", static_cast<unsigned>(arch));
    std::snprintf(out_info->backend_name, sizeof(out_info->backend_name),
                  "qnn-htp-v%u", static_cast<unsigned>(arch));
    return VOICE_ACCEL_OK;
}

bool ensure_parent_dir(const std::string& file_path) {
    const auto slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) return true;
    const std::string dir = file_path.substr(0, slash);
    struct stat st {};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
    return ::mkdir(dir.c_str(), 0755) == 0;
}

// Must be called while holding `h->run_mu`.
// Avoids attaching `qnn.htp_performance_mode` on every Run() when the requested hint matches
// this specific Ort::Session's already-active initial hint. Callers MUST update
// `*session_last_perf` only AFTER `session->Run(...)` returns without throwing.
const Ort::RunOptions& select_run_opts(
    const QnnPluginHandle* h,
    uint32_t               session_last_perf,
    uint32_t               perf_hint
) {
    if (perf_hint == h->initial_perf_hint && session_last_perf == h->initial_perf_hint) {
        return h->default_run_opts;
    }
    return h->run_opts_by_perf[perf_hint];
}

int32_t run_stateless(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (params->seq_pos != 0u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): stateless graph requires seq_pos=0");
    }
    const uint32_t B = params->batch_size;
    if (B == 0u || B > h->stateless_plan.static_batch) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run_v3(" + h->subgraph_id + "): batch_size=" + std::to_string(B) +
                " unsupported (allowed 1.." + std::to_string(h->stateless_plan.static_batch) + ")");
    }
    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);

    std::string match_err;
    if (!voice_qnn::match_stateless_call(
            h->stateless_plan,
            B,
            inputs,
            n_in,
            outputs,
            n_out,
            h->scratch_in_map.data(),
            h->scratch_out_map.data(),
            h->scratch_in_copy.data(),
            h->scratch_out_copy.data(),
            &match_err)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3(" + h->subgraph_id + "): " + match_err);
    }

    const size_t n_slots_in = h->stateless_plan.inputs.size();
    for (size_t s = 0; s < n_slots_in; ++s) {
        const VoiceTensorIn& caller = inputs[h->scratch_in_map[s]];
        const size_t copy_n = h->scratch_in_copy[s];
        if (!all_finite(caller.data, copy_n)) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3(" + h->subgraph_id + "): non-finite input tensor element");
        }
    }

    for (size_t s = 0; s < n_slots_in; ++s) {
        const VoiceTensorIn& caller = inputs[h->scratch_in_map[s]];
        const size_t copy_n = h->scratch_in_copy[s];
        auto& dst = h->stateless_in_bufs[s];
        std::memcpy(dst.data(), caller.data, copy_n * sizeof(float));
        if (copy_n < dst.size()) {
            std::fill(dst.begin() + static_cast<std::ptrdiff_t>(copy_n), dst.end(), 0.0f);
        }
    }

    try {
        const Ort::RunOptions& run_opts =
            select_run_opts(h, h->session_last_perf_hint, params->perf_hint);

        h->session->Run(
            run_opts,
            h->stateless_in_names.data(),
            h->stateless_in_tensors.data(),
            h->stateless_in_tensors.size(),
            h->stateless_out_names.data(),
            h->stateless_out_tensors.data(),
            h->stateless_out_tensors.size());
        h->session_last_perf_hint = params->perf_hint;

        const size_t n_slots_out = h->stateless_plan.outputs.size();
        for (size_t s = 0; s < n_slots_out; ++s) {
            const VoiceTensorOut& caller = outputs[h->scratch_out_map[s]];
            std::memcpy(caller.data, h->stateless_out_bufs[s].data(),
                        h->scratch_out_copy[s] * sizeof(float));
        }
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(
            h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown stateless exception");
    }
}

// Keep fixed physical lanes across decode steps, even when shorter sentences finish.
int32_t run_lm_batch(QnnPluginHandle* h, const VoiceAccelRunParams* params,
                     const VoiceTensorIn* in, uint32_t ni, const VoiceTensorOut* out, uint32_t no) {
    auto valid = [](const auto& t, const char* name, size_t n) {
        return t.name && t.data && std::strcmp(t.name, name) == 0 && t.rank == 1 && t.dims[0] == n;
    };
    // ABI v3 max_batch is library-wide. This read-only query reports the actual
    // per-shard capability after optional session creation and binding.
    if (ni == 1 && no == 1 && valid(in[0], "query_b4", 1) && valid(out[0], "b4_ready", 1)) {
        out[0].data[0] = h->b4 ? 1.0f : 0.0f;
        return VOICE_ACCEL_OK;
    }
    if (!h->b4 || no != 1 || !out->data || !out->name || ni == 0)
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 unavailable or invalid descriptors");
    std::lock_guard<std::mutex> lock(h->run_mu);
    auto& b = *h->b4;
    const size_t S = h->kv.max_seq;
    const size_t D = h->kv.head_dim;
    const size_t H = h->kv.hidden_dim;
    const size_t KV = h->kv.kv_heads;
    const uint32_t L = h->kv.layers;
    // Copy the verified B1 prefix once after each prefill. Decode never modifies B1 KV.
    if (ni == 1 && valid(in[0], "save_lane", 1) && valid(out[0], "saved", 1)) {
        const float lane = in[0].data[0];
        if (!(lane >= 0 && lane < 4) || lane != static_cast<int>(lane) ||
            h->lm_kv_valid_len == 0 || h->lm_kv_valid_len > S) return VOICE_ACCEL_ERR_INVALID;
        const size_t id = static_cast<size_t>(lane);
        b.positions[id] = h->lm_kv_valid_len;
        const size_t count = KV * S * D;
        for (uint32_t l = 0; l < L; ++l) {
            std::copy_n(h->lm_k_in_bufs[l].data(), count, b.lm_k_in_bufs[l].data() + id * count);
            std::copy_n(h->lm_v_in_bufs[l].data(), count, b.lm_v_in_bufs[l].data() + id * count);
        }
        out[0].data[0] = static_cast<float>(b.positions[id]);
        return VOICE_ACCEL_OK;
    }
    if (ni != (h->kv.has_rope ? 4u : 2u) || !valid(in[0], "x_in", 4 * H) ||
        !valid(in[1], "positions", 4) || !valid(out[0], "x_out", 4 * H) ||
        (h->kv.has_rope && (!valid(in[2], "cos_t", 4 * D) || !valid(in[3], "sin_t", 4 * D))))
        return VOICE_ACCEL_ERR_INVALID;
    for (size_t i = 0; i < 4; ++i) {
        const float pos = in[1].data[i];
        if (pos != -1 && (pos != b.positions[i] || b.positions[i] >= S || b.positions[i] == 0))
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "LM B4 position mismatch");
        auto mask = b.lm_mask_buf.data() + i * (S + 1);
        const size_t n = pos == -1 ? 0 : b.positions[i];
        std::fill(mask, mask + n, 0.f);
        std::fill(mask + n, mask + S, kLmMaskNeg);
        mask[S] = 0;
    }
    std::copy_n(in[0].data, 4 * H, b.lm_x_in_buf.data());
    if (h->kv.has_rope) {
        std::copy_n(in[2].data, 4 * D, b.lm_cos_buf.data());
        std::copy_n(in[3].data, 4 * D, b.lm_sin_buf.data());
    }
    const Ort::RunOptions& run_opts =
        select_run_opts(h, b.last_perf_hint, params->perf_hint);
    b.session->Run(run_opts, b.lm_in_names.data(),
                   b.lm_in_tensors.data(), b.lm_in_names.size(), b.lm_out_names.data(),
                   b.lm_out_tensors.data(), b.lm_out_names.size());
    b.last_perf_hint = params->perf_hint;
    if (!all_finite(b.lm_x_out_buf.data(), 4 * H)) return VOICE_ACCEL_ERR_RUNTIME;
    for (size_t i = 0; i < 4; ++i) {
        if (in[1].data[i] == -1) continue;
        const size_t pos = b.positions[i]++;
        for (uint32_t l = 0; l < L; ++l) {
            for (size_t head = 0; head < KV; ++head) {
                const size_t row = i * KV + head;
                const size_t dst = (row * S + pos) * D;
                std::copy_n(b.lm_k_out_bufs[l].data() + row * D, D, b.lm_k_in_bufs[l].data() + dst);
                std::copy_n(b.lm_v_out_bufs[l].data() + row * D, D, b.lm_v_in_bufs[l].data() + dst);
            }
        }
    }
    std::copy_n(b.lm_x_out_buf.data(), 4 * H, out[0].data);
    return VOICE_ACCEL_OK;
}

int32_t run_lm_shard(
    QnnPluginHandle*           h,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    if (params->batch_size != 1u) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_UNSUP,
            "voice_accel_run(" + h->subgraph_id + "): LM shard requires batch_size=1");
    }
    const uint32_t L = h->kv.layers;
    const bool has_rope = h->kv.has_rope;
    const size_t H = h->kv.hidden_dim;
    const size_t KV = h->kv.kv_heads;
    const size_t HD = h->kv.head_dim;
    const size_t max_seq = h->kv.max_seq;
    const uint32_t pos = params->seq_pos;
    if (pos >= max_seq) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): kv pos=" + std::to_string(pos) +
                " >= max_seq=" + std::to_string(max_seq));
    }

    const uint32_t expected_in = has_rope ? 3u : 1u;
    if (n_in != expected_in || n_out != 1u) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: LM shard tensor count mismatch");
    }
    const VoiceTensorIn* t_x = nullptr;
    const VoiceTensorIn* t_cos = nullptr;
    const VoiceTensorIn* t_sin = nullptr;
    for (uint32_t i = 0; i < n_in; ++i) {
        if (inputs[i].name == nullptr || inputs[i].data == nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: NULL LM input");
        }
        const VoiceTensorIn** slot = nullptr;
        if (std::strcmp(inputs[i].name, "x_in") == 0) slot = &t_x;
        else if (has_rope && std::strcmp(inputs[i].name, "cos_t") == 0) slot = &t_cos;
        else if (has_rope && std::strcmp(inputs[i].name, "sin_t") == 0) slot = &t_sin;
        else {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: unknown LM input");
        }
        if (*slot != nullptr) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: duplicate LM input");
        }
        *slot = &inputs[i];
    }

    if (outputs[0].name == nullptr || outputs[0].data == nullptr ||
        std::strcmp(outputs[0].name, "x_out") != 0) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: invalid LM output descriptor");
    }
    const VoiceTensorOut* t_out = &outputs[0];

    if (t_x == nullptr || (has_rope && (t_cos == nullptr || t_sin == nullptr))) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: missing required LM input");
    }

    if (t_x->rank != 3u || t_x->dims[0] != 1u || t_x->dims[2] != H ||
        t_out->rank != 3u || t_out->dims[0] != 1u || t_out->dims[2] != H ||
        t_x->dims[1] != t_out->dims[1]) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): x_in/x_out must be [1, seq_len, " +
                std::to_string(H) + "]");
    }
    const uint32_t seq_len = t_x->dims[1];
    if (seq_len == 0u || static_cast<size_t>(seq_len) > max_seq - static_cast<size_t>(pos)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): pos+seq_len (" + std::to_string(pos) + "+" +
                std::to_string(seq_len) + ") exceeds max_seq=" + std::to_string(max_seq));
    }
    if (!all_finite(t_x->data, static_cast<size_t>(seq_len) * H)) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite LM x_in");
    }
    if (has_rope) {
        if (t_cos->rank != 4u || t_cos->dims[0] != 1u || t_cos->dims[1] != 1u ||
            t_cos->dims[2] != seq_len || t_cos->dims[3] != HD ||
            t_sin->rank != 4u || t_sin->dims[0] != 1u || t_sin->dims[1] != 1u ||
            t_sin->dims[2] != seq_len || t_sin->dims[3] != HD) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3: cos_t/sin_t must be rank-4 [1, 1, seq_len, " +
                    std::to_string(HD) + "]");
        }
        const size_t expected_rope = static_cast<size_t>(seq_len) * HD;
        if (!all_finite(t_cos->data, expected_rope) || !all_finite(t_sin->data, expected_rope)) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-finite RoPE cos_t/sin_t");
        }
    }

    if (params->perf_hint >= h->run_opts_by_perf.size()) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
    }

    std::lock_guard<std::mutex> lock(h->run_mu);

    // Clear ONLY dirty stale KV positions at or after `pos`.
    // - `pos == 0`: clear `[0..dirty)` (guarantees zero cross-utterance leakage).
    // - `0 < pos < lm_kv_valid_len`: in-place rewind to verified prefix boundary, clearing `[pos..dirty)`.
    // - `pos > lm_kv_valid_len`: reject out-of-order jump so unpopulated KV slots are never attended.
    uint32_t clear_start = 0u;
    uint32_t clear_count = 0u;
    uint32_t new_valid = 0u;
    uint32_t new_dirty = 0u;
    if (!voice_qnn::compute_lm_kv_clear_range(
            pos,
            h->lm_kv_valid_len,
            h->lm_kv_dirty_len,
            static_cast<uint32_t>(max_seq),
            &clear_start,
            &clear_count,
            &new_valid,
            &new_dirty)) {
        return set_handle_error(
            h, VOICE_ACCEL_ERR_INVALID,
            "voice_accel_run(" + h->subgraph_id + "): pos=" + std::to_string(pos) +
                " exceeds valid KV prefix len=" + std::to_string(h->lm_kv_valid_len));
    }
    if (clear_count > 0u) {
        const size_t clear_bytes = static_cast<size_t>(clear_count) * HD * sizeof(float);
        for (uint32_t li = 0; li < L; ++li) {
            for (size_t head = 0; head < KV; ++head) {
                const size_t off = (head * max_seq + static_cast<size_t>(clear_start)) * HD;
                std::memset(h->lm_k_in_bufs[li].data() + off, 0, clear_bytes);
                std::memset(h->lm_v_in_bufs[li].data() + off, 0, clear_bytes);
            }
        }
    }
    h->lm_kv_valid_len = new_valid;
    h->lm_kv_dirty_len = new_dirty;

    try {
        if (seq_len >= 2u && h->lm_pf16_session != nullptr &&
            static_cast<size_t>(seq_len) <= h->kv_prefill_chunk) {
            const Ort::RunOptions& run_opts =
                select_run_opts(h, h->pf16_last_perf_hint, params->perf_hint);
            // Fast weight-shared chunked causal prefill path.
            const size_t S = h->kv_prefill_chunk;
            const size_t total_kv = max_seq + S;
            for (size_t q = 0; q < S; ++q) {
                float* row = h->lm_pf16_mask_buf.data() + q * total_kv;
                for (size_t s = 0; s < pos; ++s) row[s] = 0.0f;
                for (size_t s = pos; s < max_seq; ++s) row[s] = kLmMaskNeg;
                for (size_t k = 0; k <= q; ++k) row[max_seq + k] = 0.0f;
                for (size_t k = q + 1; k < S; ++k) row[max_seq + k] = kLmMaskNeg;
            }

            const size_t valid_x = static_cast<size_t>(seq_len) * H;
            std::memcpy(h->lm_pf16_x_in_buf.data(), t_x->data, valid_x * sizeof(float));
            if (static_cast<size_t>(seq_len) < S) {
                std::memset(
                    h->lm_pf16_x_in_buf.data() + valid_x,
                    0,
                    (S - static_cast<size_t>(seq_len)) * H * sizeof(float));
            }
            if (has_rope) {
                const size_t valid_rope = static_cast<size_t>(seq_len) * HD;
                std::memcpy(h->lm_pf16_cos_buf.data(), t_cos->data, valid_rope * sizeof(float));
                std::memcpy(h->lm_pf16_sin_buf.data(), t_sin->data, valid_rope * sizeof(float));
                for (size_t q = seq_len; q < S; ++q) {
                    float* c_dst = h->lm_pf16_cos_buf.data() + q * HD;
                    float* s_dst = h->lm_pf16_sin_buf.data() + q * HD;
                    std::fill(c_dst, c_dst + HD, 1.0f);
                    std::fill(s_dst, s_dst + HD, 0.0f);
                }
            }

            h->lm_pf16_session->Run(
                run_opts,
                h->lm_pf16_in_names.data(),
                h->lm_pf16_in_tensors.data(),
                h->lm_pf16_in_names.size(),
                h->lm_pf16_out_names.data(),
                h->lm_pf16_out_tensors.data(),
                h->lm_pf16_out_names.size());
            h->pf16_last_perf_hint = params->perf_hint;

            // Scatter ONLY valid [0..seq_len) tokens per head from [1, KV, S, HD] into [1, KV, max_seq, HD].
            const size_t copy_bytes = static_cast<size_t>(seq_len) * HD * sizeof(float);
            for (uint32_t li = 0; li < L; ++li) {
                for (size_t head = 0; head < KV; ++head) {
                    const size_t dst_off = (head * max_seq + static_cast<size_t>(pos)) * HD;
                    const size_t src_off = (head * S) * HD;
                    std::memcpy(
                        h->lm_k_in_bufs[li].data() + dst_off,
                        h->lm_pf16_k_out_bufs[li].data() + src_off,
                        copy_bytes);
                    std::memcpy(
                        h->lm_v_in_bufs[li].data() + dst_off,
                        h->lm_pf16_v_out_bufs[li].data() + src_off,
                        copy_bytes);
                }
            }
            std::memcpy(t_out->data, h->lm_pf16_x_out_buf.data(), valid_x * sizeof(float));
        } else {
            // Single-token decode (seq_len == 1) or fallback when chunked prefill context is absent/smaller.
            for (uint32_t q = 0; q < seq_len; ++q) {
                const uint32_t cur_pos = pos + q;
                for (size_t s = 0; s < cur_pos; ++s) {
                    h->lm_mask_buf[s] = 0.0f;
                }
                for (size_t s = cur_pos; s < max_seq; ++s) {
                    h->lm_mask_buf[s] = kLmMaskNeg;
                }
                h->lm_mask_buf[max_seq] = 0.0f;

                std::memcpy(
                    h->lm_x_in_buf.data(),
                    t_x->data + static_cast<size_t>(q) * H,
                    H * sizeof(float));
                if (has_rope) {
                    std::memcpy(
                        h->lm_cos_buf.data(),
                        t_cos->data + static_cast<size_t>(q) * HD,
                        HD * sizeof(float));
                    std::memcpy(
                        h->lm_sin_buf.data(),
                        t_sin->data + static_cast<size_t>(q) * HD,
                        HD * sizeof(float));
                }

                const Ort::RunOptions& run_opts =
                    select_run_opts(h, h->session_last_perf_hint, params->perf_hint);
                h->session->Run(
                    run_opts,
                    h->lm_in_names.data(),
                    h->lm_in_tensors.data(),
                    h->lm_in_names.size(),
                    h->lm_out_names.data(),
                    h->lm_out_tensors.data(),
                    h->lm_out_names.size());
                h->session_last_perf_hint = params->perf_hint;

                // Scatter [1, KV, 1, HD] outputs into persistent [1, KV, max_seq, HD] KV buffers.
                for (uint32_t li = 0; li < L; ++li) {
                    for (size_t head = 0; head < KV; ++head) {
                        const size_t dst_off = (head * max_seq + static_cast<size_t>(cur_pos)) * HD;
                        const size_t src_off = head * HD;
                        std::memcpy(
                            h->lm_k_in_bufs[li].data() + dst_off,
                            h->lm_k_out_bufs[li].data() + src_off,
                            HD * sizeof(float));
                        std::memcpy(
                            h->lm_v_in_bufs[li].data() + dst_off,
                            h->lm_v_out_bufs[li].data() + src_off,
                            HD * sizeof(float));
                    }
                }

                std::memcpy(
                    t_out->data + static_cast<size_t>(q) * H,
                    h->lm_x_out_buf.data(),
                    H * sizeof(float));
            }
        }

        h->lm_kv_valid_len = pos + seq_len;
        h->lm_kv_dirty_len = std::max(h->lm_kv_dirty_len, h->lm_kv_valid_len);
        h->last_error[0] = '\0';
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        h->lm_kv_valid_len = 0u;
        h->lm_kv_dirty_len = static_cast<uint32_t>(max_seq);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        h->lm_kv_valid_len = 0u;
        h->lm_kv_dirty_len = static_cast<uint32_t>(max_seq);
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown LM exception");
    }
}

}  // namespace

extern "C" {

VOICE_PLUGIN_EXPORT int32_t voice_accel_probe_v3(
    const char*     runtime_dir,
    const char*     requested_target_tag,
    VoiceAccelInfo* out_info
) {
    try {
        std::string err;
        int32_t rc = probe_internal(runtime_dir, requested_target_tag, out_info, &err);
        if (rc != VOICE_ACCEL_OK) {
            VOICE_QNN_LOGW("probe_v3 failed: %s", err.c_str());
            set_global_error(err);
        } else {
            set_global_error("");
        }
        return rc;
    } catch (const std::exception& e) {
        set_global_error_cstr(e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        set_global_error_cstr("voice_accel_probe_v3: unknown C++ exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_prepare_cache_v3(
    const char* runtime_dir,
    const char* source_path,
    const char* out_ctx_path,
    uint32_t    opt_level
) {
    std::string tmp_path;
    try {
        if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
            source_path == nullptr || source_path[0] == '\0' ||
            out_ctx_path == nullptr || out_ctx_path[0] == '\0') {
            set_global_error_cstr("voice_accel_prepare_cache_v3: invalid NULL/empty argument");
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string rdir(runtime_dir);
        const std::string src(source_path);
        const std::string dst(out_ctx_path);

        if (!file_readable(src)) {
            set_global_error("voice_accel_prepare_cache_v3: source graph unreadable: " + src);
            return VOICE_ACCEL_ERR_IO;
        }
        if (!file_readable(join_path(rdir, "libQnnHtp.so")) ||
            !file_readable(join_path(rdir, "libQnnHtpPrepare.so"))) {
            set_global_error("voice_accel_prepare_cache_v3: libQnnHtp.so or libQnnHtpPrepare.so missing in " + rdir);
            return VOICE_ACCEL_ERR_UNSUP;
        }

        ensure_parent_dir(dst);
        std::string adsp_err;
        if (!configure_adsp_env(rdir, &adsp_err)) {
            set_global_error("voice_accel_prepare_cache_v3: " + adsp_err);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        const uint32_t clamped_opt = (opt_level == 0u) ? 3u : std::min<uint32_t>(opt_level, 3u);
        tmp_path = dst + ".tmp." + std::to_string(static_cast<long>(::getpid())) + ".onnx";
        ::unlink(tmp_path.c_str());

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
        opts.AddConfigEntry("ep.context_enable", "1");
        opts.AddConfigEntry("ep.context_embed_mode", "1");
        opts.AddConfigEntry("ep.context_file_path", tmp_path.c_str());

        std::unordered_map<std::string, std::string> qnn_opts;
        qnn_opts["backend_path"] = join_path(rdir, "libQnnHtp.so");
        qnn_opts["htp_performance_mode"] = "sustained_high_performance";
        qnn_opts["htp_graph_finalization_optimization_mode"] = std::to_string(clamped_opt);
        qnn_opts["enable_htp_fp16_precision"] = "1";
        qnn_opts["qnn_context_priority"] = "high";
        opts.AppendExecutionProvider("QNN", qnn_opts);

        {
            Ort::Session compile_sess(get_ort_env(), src.c_str(), opts);
            (void)compile_sess;
        }

        if (!file_nonempty(tmp_path)) {
            ::unlink(tmp_path.c_str());
            set_global_error("voice_accel_prepare_cache_v3: QNN EP did not produce context binary at " + tmp_path);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        if (::rename(tmp_path.c_str(), dst.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            set_global_error("voice_accel_prepare_cache_v3: atomic rename failed to " + dst);
            return VOICE_ACCEL_ERR_IO;
        }

        set_global_error_cstr("");
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        if (!tmp_path.empty()) ::unlink(tmp_path.c_str());
        set_global_error_cstr(e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        if (!tmp_path.empty()) ::unlink(tmp_path.c_str());
        set_global_error_cstr("voice_accel_prepare_cache_v3: unknown C++ exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_open_v3(
    const char*                 runtime_dir,
    const char*                 cache_dir,
    const uint8_t               model_fp[16],
    const char*                 subgraph_id,
    const VoiceAccelOpenConfig* config,
    void**                      out_handle
) {
    try {
        if (out_handle != nullptr) {
            *out_handle = nullptr;
        }
        if (runtime_dir == nullptr || runtime_dir[0] == '\0' ||
            model_fp == nullptr ||
            subgraph_id == nullptr || subgraph_id[0] == '\0' ||
            config == nullptr ||
            out_handle == nullptr) {
            set_global_error_cstr("voice_accel_open_v3: invalid NULL/empty argument");
            return VOICE_ACCEL_ERR_INVALID;
        }

        if (config->abi_version != VOICE_ACCEL_ABI_VERSION) {
            set_global_error("voice_accel_open_v3: unsupported config abi_version=" +
                             std::to_string(config->abi_version) + " (expected " +
                             std::to_string(VOICE_ACCEL_ABI_VERSION) + ")");
            return VOICE_ACCEL_ERR_UNSUP;
        }
        if (config->flags != 0u || config->reserved != 0u) {
            set_global_error_cstr("voice_accel_open_v3: non-zero config.flags/reserved");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (::strnlen(config->target_tag, sizeof(config->target_tag)) == sizeof(config->target_tag)) {
            set_global_error_cstr("voice_accel_open_v3: config.target_tag missing NUL terminator");
            return VOICE_ACCEL_ERR_INVALID;
        }
        const char* init_perf = resolve_perf_mode(config->initial_perf_hint);
        if (init_perf == nullptr) {
            set_global_error("voice_accel_open_v3: invalid initial_perf_hint=" +
                             std::to_string(config->initial_perf_hint));
            return VOICE_ACCEL_ERR_INVALID;
        }

        const std::string sg(subgraph_id);
        if (!voice_qnn::is_safe_manifest_filename(sg + ".ctx.onnx")) {
            set_global_error("voice_accel_open_v3: unsafe or empty subgraph_id '" + sg + "'");
            return VOICE_ACCEL_ERR_INVALID;
        }

        VoiceAccelInfo info{};
        std::string probe_err;
        int32_t prc = probe_internal(runtime_dir, config->target_tag, &info, &probe_err);
        if (prc != VOICE_ACCEL_OK) {
            set_global_error(probe_err);
            return prc;
        }
        uint16_t probed_arch = 0;
        if (!parse_qnn_target_tag(info.target_tag, &probed_arch)) {
            set_global_error_cstr("voice_accel_open_v3: invalid probed target_tag");
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        const std::string rdir(runtime_dir);
        const std::string cdir = (cache_dir != nullptr) ? std::string(cache_dir) : std::string();

        std::string adsp_err;
        if (!configure_adsp_env(rdir, &adsp_err)) {
            set_global_error("voice_accel_open_v3: " + adsp_err);
            return VOICE_ACCEL_ERR_RUNTIME;
        }

        if (cdir.empty()) {
            set_global_error("voice_accel_open_v3: empty cache_dir is not permitted");
            return VOICE_ACCEL_ERR_INVALID;
        }
        const bool isolated_cache_dir = (cdir != rdir);
        const std::string cdir_manifest = join_path(cdir, "accel_bundle_manifest.json");
        const std::string rdir_manifest = join_path(rdir, "accel_bundle_manifest.json");
        const std::string cdir_ctx = join_path(cdir, sg + ".ctx.onnx");
        const std::string rt_ctx = join_path(rdir, sg + ".ctx.onnx");

        // Manifest-verified precompiled `.ctx.onnx` ALWAYS takes strict priority.
        // When `cache_dir` is a distinct staged directory (`isolated_cache_dir`, e.g. Android
        // `cacheDir/accel/qnn/gen_<hash>`), NEVER fall back to scanning `runtime_dir` for stale graphs!
        std::string load_path;
        std::string pf16_path, b4_path;
        const bool has_precompiled_cdir = (file_nonempty(cdir_manifest) || file_nonempty(cdir_ctx));
        const bool has_precompiled_rdir = (!isolated_cache_dir && (file_nonempty(rdir_manifest) || file_nonempty(rt_ctx)));
        const bool is_precompiled = (has_precompiled_cdir || has_precompiled_rdir);
        size_t manifest_lm_max_seq = 0u;

        if (is_precompiled) {
            const std::string bundle_dir = has_precompiled_cdir ? cdir : rdir;
            // For optional shards omitted by a valid manifest (e.g. Hybrid bundles),
            // return VOICE_ACCEL_ERR_UNSUP (missing promised shards still fail with IO/INVALID).
            if (voice_qnn::manifest_declares_subgraph(bundle_dir, sg) == 0) {
                set_global_error("voice_accel_open_v3(" + sg + "): subgraph not bundled in this manifest");
                return VOICE_ACCEL_ERR_UNSUP;
            }
            const std::string primary_name = sg + ".ctx.onnx";
            load_path = join_path(bundle_dir, primary_name);
            if (!file_nonempty(load_path)) {
                set_global_error("voice_accel_open_v3(" + sg + "): missing precompiled context " + load_path);
                return VOICE_ACCEL_ERR_IO;
            }
            std::string pf16_name;
            {
                const std::string candidate = join_path(bundle_dir, sg + ".pf16.ctx.onnx");
                if (file_nonempty(candidate)) {
                    pf16_path = candidate;
                    pf16_name = sg + ".pf16.ctx.onnx";
                }
            }
            std::string manifest_err;
            if (!voice_qnn::verify_precompiled_bundle_manifest(
                    bundle_dir, model_fp, "qnn", std::string(info.target_tag), sg, primary_name, pf16_name, &manifest_err, &manifest_lm_max_seq)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + manifest_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (voice_qnn::manifest_declares_subgraph(bundle_dir, sg + ".b4") == 1) {
                const std::string sibling = sg + ".b4.ctx.onnx";
                size_t b4_seq = 0;
                if (pf16_path.empty() || !voice_qnn::verify_precompiled_bundle_manifest(
                        bundle_dir, model_fp, "qnn", std::string(info.target_tag), sg + ".b4",
                        sibling, "", &manifest_err, &b4_seq) || b4_seq != manifest_lm_max_seq) {
                    // Never load an unverified sibling. The B1 graph and its external
                    // weights have already passed independent manifest verification.
                    VOICE_QNN_LOGW("%s: skipping invalid B4 sibling (%s)", sg.c_str(), manifest_err.c_str());
                } else {
                    b4_path = join_path(bundle_dir, sibling);
                }
            }
        } else {
            // Online source-`.onnx` compilation is strictly opt-in for explicit non-Android CLI workflows.
#ifdef __ANDROID__
            set_global_error("voice_accel_open_v3(" + sg + "): missing manifest-verified precompiled context (online .onnx shadowing disabled on Android)");
            return VOICE_ACCEL_ERR_IO;
#else
            const char* allow_online = std::getenv("VOICE_QNN_ALLOW_ONLINE_COMPILE");
            if (!allow_online || std::strcmp(allow_online, "1") != 0) {
                set_global_error("voice_accel_open_v3(" + sg + "): no manifest-verified precompiled context found (set VOICE_QNN_ALLOW_ONLINE_COMPILE=1 for explicit CLI source .onnx)");
                return VOICE_ACCEL_ERR_IO;
            }
            std::string src_onnx;
            if (!voice_qnn::resolve_online_source_onnx(rdir, cdir, sg, &src_onnx)) {
                set_global_error("voice_accel_open_v3(" + sg + "): no source ONNX in cache_dir or precompiled context found");
                return VOICE_ACCEL_ERR_IO;
            }
            const std::string graph_id = voice_qnn::compute_graph_export_identity(
                rdir, model_fp, sg, probed_arch, static_cast<uint32_t>(ORT_API_VERSION), src_onnx);
            if (graph_id.empty()) {
                set_global_error("voice_accel_open_v3: failed to hash source ONNX graph: " + src_onnx);
                return VOICE_ACCEL_ERR_IO;
            }
            if (!cdir.empty()) {
                const std::string fname =
                    voice_qnn::build_qnn_cache_filename(model_fp, sg, probed_arch, graph_id);
                const std::string ctx_cache_path = join_path(cdir, fname);
                if (file_nonempty(ctx_cache_path)) {
                    load_path = ctx_cache_path;
                } else {
                    if ((info.flags & VOICE_ACCEL_FLAG_PREPARE) == 0u) {
                        set_global_error("voice_accel_open_v3: cache miss for graph identity " + graph_id +
                                         " and libQnnHtpPrepare.so is missing");
                        return VOICE_ACCEL_ERR_UNSUP;
                    }
                    int32_t crc = voice_accel_prepare_cache_v3(rdir.c_str(), src_onnx.c_str(), ctx_cache_path.c_str(), 3u);
                    if (crc != VOICE_ACCEL_OK) return crc;
                    load_path = ctx_cache_path;
                }
            } else {
                if ((info.flags & VOICE_ACCEL_FLAG_PREPARE) == 0u) {
                    set_global_error("voice_accel_open_v3: uncompiled ONNX requires libQnnHtpPrepare.so");
                    return VOICE_ACCEL_ERR_UNSUP;
                }
                load_path = src_onnx;
            }
#endif
        }

        auto h = std::make_unique<QnnPluginHandle>();
        h->subgraph_id = sg;
        h->runtime_dir = rdir;
        h->model_path = load_path;
        h->hexagon_arch = probed_arch;

        const QnnRuntimeEnv qnn_env = read_qnn_runtime_env();
        bool try_shmem = !qnn_env.disable_shmem;
        bool shmem_fallback = false;
        bool shmem_active = false;

        auto make_qnn_opts = [&](bool share_ctx, bool stop_share, bool use_shmem) {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(1);
            opts.SetInterOpNumThreads(1);
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
            if (share_ctx) {
                opts.AddConfigEntry("ep.share_ep_contexts", "1");
            }
            if (stop_share) {
                opts.AddConfigEntry("ep.stop_share_ep_contexts", "1");
            }

            std::unordered_map<std::string, std::string> qnn_opts;
            qnn_opts["backend_path"] = join_path(rdir, "libQnnHtp.so");
            qnn_opts["htp_performance_mode"] = init_perf;
            qnn_opts["htp_graph_finalization_optimization_mode"] = "3";
            qnn_opts["enable_htp_fp16_precision"] = "1";
            qnn_opts["qnn_context_priority"] = "high";
            if (use_shmem) {
                qnn_opts["enable_htp_shared_memory_allocator"] = "1";
            }
            if (!qnn_env.rpc_latency.empty()) {
                qnn_opts["rpc_control_latency"] = qnn_env.rpc_latency;
            }
            opts.AppendExecutionProvider("QNN", qnn_opts);
            return opts;
        };

        if (!pf16_path.empty()) {
            // Serialize paired weight-shared session creation on the shared Ort::Env.
            static std::mutex g_ort_share_mu;
            std::lock_guard<std::mutex> share_lock(g_ort_share_mu);
            auto reset_sessions = [&]() {
                h->b4.reset();
                h->lm_pf16_session.reset();
                h->session.reset();
            };
            auto open_shared_locked = [&](bool use_shmem) {
                auto opts_m1 = make_qnn_opts(/*share_ctx=*/true, /*stop_share=*/false, use_shmem);
                h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts_m1);
                auto opts_pf16 = make_qnn_opts(true, b4_path.empty(), use_shmem);
                h->lm_pf16_session = std::make_unique<Ort::Session>(
                    get_ort_env(), pf16_path.c_str(), opts_pf16);
                if (!b4_path.empty()) {
                    auto opts_b4 = make_qnn_opts(true, true, use_shmem);
                    h->b4 = std::make_unique<BatchDecode>();
                    h->b4->session = std::make_unique<Ort::Session>(
                        get_ort_env(), b4_path.c_str(), opts_b4);
                }
            };
            if (try_shmem) {
                try {
                    open_shared_locked(/*use_shmem=*/true);
                } catch (const std::exception& e) {
                    VOICE_QNN_LOGW("%s: session open failed with enable_htp_shared_memory_allocator=1 (%s); retrying without shmem",
                                   sg.c_str(), e.what());
                    reset_sessions();
                    try_shmem = false;
                    shmem_fallback = true;
                } catch (...) {
                    VOICE_QNN_LOGW("%s: session open failed with enable_htp_shared_memory_allocator=1; retrying without shmem",
                                   sg.c_str());
                    reset_sessions();
                    try_shmem = false;
                    shmem_fallback = true;
                }
            }
            if (!h->session) {
                try {
                    open_shared_locked(/*use_shmem=*/false);
                } catch (...) {
                    // Close the shared EP slot while still holding g_ort_share_mu.
                    // A failure of the standalone B1 retry must propagate to the caller.
                    VOICE_QNN_LOGW("%s: optional LM session failed, reopening B1", sg.c_str());
                    reset_sessions();
                    auto standalone = make_qnn_opts(true, true, /*use_shmem=*/false);
                    h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), standalone);
                }
            }
        } else if (try_shmem) {
            try {
                auto opts = make_qnn_opts(/*share_ctx=*/false, /*stop_share=*/false, /*use_shmem=*/true);
                h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts);
            } catch (const std::exception& e) {
                VOICE_QNN_LOGW("%s: session open failed with enable_htp_shared_memory_allocator=1 (%s); retrying without shmem",
                               sg.c_str(), e.what());
                h->session.reset();
                try_shmem = false;
                shmem_fallback = true;
                auto opts = make_qnn_opts(/*share_ctx=*/false, /*stop_share=*/false, /*use_shmem=*/false);
                h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts);
            } catch (...) {
                VOICE_QNN_LOGW("%s: session open failed with enable_htp_shared_memory_allocator=1; retrying without shmem",
                               sg.c_str());
                h->session.reset();
                try_shmem = false;
                shmem_fallback = true;
                auto opts = make_qnn_opts(/*share_ctx=*/false, /*stop_share=*/false, /*use_shmem=*/false);
                h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts);
            }
        } else {
            auto opts = make_qnn_opts(/*share_ctx=*/false, /*stop_share=*/false, /*use_shmem=*/false);
            h->session = std::make_unique<Ort::Session>(get_ort_env(), load_path.c_str(), opts);
        }

        h->mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const OrtMemoryInfo* shared_mem_info_ptr = nullptr;
        if (try_shmem) {
            try {
                Ort::MemoryInfo mi("QnnHtpShared", OrtAllocatorType::OrtDeviceAllocator, 0, OrtMemTypeDefault);
                Ort::Allocator alloc(*h->session, mi);
                h->shared_mem_info = std::move(mi);
                h->shared_alloc = std::move(alloc);
            } catch (const std::exception& e) {
                VOICE_QNN_LOGW("%s: direct QnnHtpShared allocator lookup failed (%s); probing input MemoryInfo",
                               sg.c_str(), e.what());
                h->shared_alloc = Ort::Allocator{nullptr};
                h->shared_mem_info = Ort::MemoryInfo{nullptr};
            } catch (...) {
                VOICE_QNN_LOGW("%s: direct QnnHtpShared allocator lookup failed; probing input MemoryInfo",
                               sg.c_str());
                h->shared_alloc = Ort::Allocator{nullptr};
                h->shared_mem_info = Ort::MemoryInfo{nullptr};
            }

            if (h->shared_alloc == nullptr) {
                try {
                    const auto in_mem_infos = h->session->GetMemoryInfoForInputs();
                    for (const auto& info : in_mem_infos) {
                        if (info == nullptr) continue;
                        if (info.GetAllocatorName() == "QnnHtpShared") {
                            Ort::Allocator alloc(*h->session, info);
                            Ort::MemoryInfo mi(
                                "QnnHtpShared",
                                info.GetAllocatorType(),
                                info.GetDeviceId(),
                                info.GetMemoryType());
                            h->shared_mem_info = std::move(mi);
                            h->shared_alloc = std::move(alloc);
                            break;
                        }
                    }
                } catch (const std::exception& e) {
                    VOICE_QNN_LOGW("%s: QnnHtpShared input MemoryInfo probe failed (%s); falling back to CPU buffers",
                                   sg.c_str(), e.what());
                    h->shared_alloc = Ort::Allocator{nullptr};
                    h->shared_mem_info = Ort::MemoryInfo{nullptr};
                } catch (...) {
                    VOICE_QNN_LOGW("%s: QnnHtpShared input MemoryInfo probe failed; falling back to CPU buffers",
                                   sg.c_str());
                    h->shared_alloc = Ort::Allocator{nullptr};
                    h->shared_mem_info = Ort::MemoryInfo{nullptr};
                }
            }

            if (h->shared_alloc != nullptr) {
                try {
                    shared_mem_info_ptr = h->shared_alloc.GetInfo();
                } catch (const std::exception& e) {
                    VOICE_QNN_LOGW("%s: QnnHtpShared Allocator::GetInfo failed (%s); using constructed MemoryInfo",
                                   sg.c_str(), e.what());
                    shared_mem_info_ptr = h->shared_mem_info;
                } catch (...) {
                    VOICE_QNN_LOGW("%s: QnnHtpShared Allocator::GetInfo failed; using constructed MemoryInfo",
                                   sg.c_str());
                    shared_mem_info_ptr = h->shared_mem_info;
                }
            }
            if (h->shared_alloc == nullptr || shared_mem_info_ptr == nullptr) {
                h->shared_alloc = Ort::Allocator{nullptr};
                h->shared_mem_info = Ort::MemoryInfo{nullptr};
                shared_mem_info_ptr = nullptr;
                shmem_fallback = true;
            }
        }
        h->initial_perf_hint = config->initial_perf_hint;
        h->session_last_perf_hint = config->initial_perf_hint;
        h->pf16_last_perf_hint = config->initial_perf_hint;
        if (h->b4) {
            h->b4->last_perf_hint = config->initial_perf_hint;
        }
        h->default_run_opts = Ort::RunOptions{};
        for (uint32_t perf = 0u; perf < h->run_opts_by_perf.size(); ++perf) {
            Ort::RunOptions opts;
            const char* perf_mode = resolve_perf_mode(perf);
            if (perf_mode == nullptr) {
                set_global_error_cstr("voice_accel_open_v3: internal perf_mode resolution failure");
                return VOICE_ACCEL_ERR_RUNTIME;
            }
            opts.AddConfigEntry(kOrtRunOptionsConfigQnnPerfMode, perf_mode);
            h->run_opts_by_perf[perf] = std::move(opts);
        }

        std::vector<voice_qnn::TensorDesc> in_descs;
        std::vector<voice_qnn::TensorDesc> out_descs;
        reflect_session_io(*h->session, &in_descs, &out_descs);
        h->mode = voice_qnn::classify_exec_mode(in_descs);

        if (h->mode == voice_qnn::ExecMode::KvStateful) {
            std::string kv_err;
            if (!voice_qnn::infer_kv_spec(
                    in_descs, out_descs, /*expected_batch=*/1u, kMinLmMaxSeq, kMaxLmMaxSeq,
                    &h->kv, &kv_err)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + kv_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (h->kv.seq_len != 1u) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): primary KV session must have seq_len=1 (got " +
                    std::to_string(h->kv.seq_len) + ")");
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (manifest_lm_max_seq != 0u && h->kv.max_seq != manifest_lm_max_seq) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): graph k_in_0 static KV max_seq=" +
                    std::to_string(h->kv.max_seq) + " conflicts with manifest compile_options.lm_max_seq=" +
                    std::to_string(manifest_lm_max_seq));
                return VOICE_ACCEL_ERR_INVALID;
            }
            if (is_precompiled && manifest_lm_max_seq == 0u && h->kv.max_seq < kDefaultLmMaxSeq) {
                set_global_error(
                    "voice_accel_open_v3(" + sg + "): legacy manifest graph k_in_0 static KV max_seq=" +
                    std::to_string(h->kv.max_seq) + " < default " + std::to_string(kDefaultLmMaxSeq));
                return VOICE_ACCEL_ERR_INVALID;
            }

            const uint32_t L = h->kv.layers;
            const bool has_rope = h->kv.has_rope;
            const size_t H = h->kv.hidden_dim;
            const size_t KV = h->kv.kv_heads;
            const size_t HD = h->kv.head_dim;
            const size_t detected_max_seq = h->kv.max_seq;

            const size_t kv_in_elems = KV * detected_max_seq * HD;
            const size_t kv_out_elems = KV * 1u * HD;
            auto clear_lm_bufs = [&]() {
                h->lm_k_in_bufs.clear();
                h->lm_v_in_bufs.clear();
                h->lm_k_out_bufs.clear();
                h->lm_v_out_bufs.clear();
                h->lm_x_in_buf.clear();
                h->lm_x_out_buf.clear();
                h->lm_mask_buf.clear();
                h->lm_cos_buf.clear();
                h->lm_sin_buf.clear();
            };
            auto alloc_lm_bufs = [&](OrtAllocator* alloc_ptr) -> bool {
                const bool use_shared = (alloc_ptr != nullptr);
                auto alloc_one = [&](FloatBuf& buf, size_t count, float fill) -> bool {
                    if (use_shared) return buf.try_assign_shared(alloc_ptr, count, fill);
                    buf.assign_cpu(count, fill);
                    return true;
                };
                clear_lm_bufs();
                if (!alloc_one(h->lm_x_in_buf, H, 0.0f) ||
                    !alloc_one(h->lm_x_out_buf, H, 0.0f) ||
                    !alloc_one(h->lm_mask_buf, detected_max_seq + 1u, kLmMaskNeg)) {
                    return false;
                }
                h->lm_mask_buf[detected_max_seq] = 0.0f;
                if (has_rope) {
                    if (!alloc_one(h->lm_cos_buf, HD, 0.0f) ||
                        !alloc_one(h->lm_sin_buf, HD, 0.0f)) {
                        return false;
                    }
                }
                h->lm_k_in_bufs.resize(L);
                h->lm_v_in_bufs.resize(L);
                h->lm_k_out_bufs.resize(L);
                h->lm_v_out_bufs.resize(L);
                for (uint32_t li = 0; li < L; ++li) {
                    if (!alloc_one(h->lm_k_in_bufs[li], kv_in_elems, 0.0f) ||
                        !alloc_one(h->lm_v_in_bufs[li], kv_in_elems, 0.0f) ||
                        !alloc_one(h->lm_k_out_bufs[li], kv_out_elems, 0.0f) ||
                        !alloc_one(h->lm_v_out_bufs[li], kv_out_elems, 0.0f)) {
                        return false;
                    }
                }
                return true;
            };

            bool use_shared_for_lm = false;
            if (h->shared_alloc != nullptr) {
                if (alloc_lm_bufs(h->shared_alloc)) {
                    use_shared_for_lm = true;
                    shmem_active = true;
                } else {
                    VOICE_QNN_LOGW("%s: QnnHtpShared LM buffer allocation failed; falling back to CPU buffers",
                                   sg.c_str());
                    shmem_fallback = true;
                    alloc_lm_bufs(nullptr);
                }
            } else {
                alloc_lm_bufs(nullptr);
            }
            const OrtMemoryInfo* lm_mem_info =
                use_shared_for_lm ? shared_mem_info_ptr : static_cast<const OrtMemoryInfo*>(h->mem_info);

            LmIoBindingTarget m1_target{};
            m1_target.x_in_buf = &h->lm_x_in_buf;
            m1_target.x_out_buf = &h->lm_x_out_buf;
            m1_target.mask_buf = &h->lm_mask_buf;
            m1_target.cos_buf = &h->lm_cos_buf;
            m1_target.sin_buf = &h->lm_sin_buf;
            m1_target.k_in_bufs = &h->lm_k_in_bufs;
            m1_target.v_in_bufs = &h->lm_v_in_bufs;
            m1_target.k_out_bufs = &h->lm_k_out_bufs;
            m1_target.v_out_bufs = &h->lm_v_out_bufs;
            m1_target.in_name_strs = &h->lm_in_name_strs;
            m1_target.in_names = &h->lm_in_names;
            m1_target.in_tensors = &h->lm_in_tensors;
            m1_target.out_name_strs = &h->lm_out_name_strs;
            m1_target.out_names = &h->lm_out_names;
            m1_target.out_tensors = &h->lm_out_tensors;

            std::string bind_err;
            if (!bind_kv_session_io(
                    in_descs, out_descs, lm_mem_info, sg, "LM", h->kv, m1_target, &bind_err)) {
                set_global_error(bind_err);
                return VOICE_ACCEL_ERR_INVALID;
            }

            if (h->b4) {
                try {
                    std::vector<voice_qnn::TensorDesc> b4_in_descs;
                    std::vector<voice_qnn::TensorDesc> b4_out_descs;
                    reflect_session_io(*h->b4->session, &b4_in_descs, &b4_out_descs);
                    voice_qnn::KvSpec b4_spec;
                    std::string b4_err;
                    if (!voice_qnn::infer_kv_spec(
                            b4_in_descs, b4_out_descs, /*expected_batch=*/4u, kMinLmMaxSeq,
                            kMaxLmMaxSeq, &b4_spec, &b4_err) ||
                        !voice_qnn::kv_sibling_compatible(
                            h->kv, b4_spec, /*require_seq_gt_1=*/false, /*expected_batch=*/4u)) {
                        VOICE_QNN_LOGW("%s: disabling incompatible B4 (%s)", sg.c_str(), b4_err.c_str());
                        h->b4.reset();
                    } else {
                        auto& b = *h->b4;
                        auto clear_b4_bufs = [&]() {
                            b.lm_k_in_bufs.clear();
                            b.lm_v_in_bufs.clear();
                            b.lm_k_out_bufs.clear();
                            b.lm_v_out_bufs.clear();
                            b.lm_x_in_buf.clear();
                            b.lm_x_out_buf.clear();
                            b.lm_mask_buf.clear();
                            b.lm_cos_buf.clear();
                            b.lm_sin_buf.clear();
                        };
                        auto alloc_b4_bufs = [&](OrtAllocator* alloc_ptr) -> bool {
                            const bool use_shared = (alloc_ptr != nullptr);
                            auto alloc_one = [&](FloatBuf& buf, size_t count) -> bool {
                                if (use_shared) return buf.try_assign_shared(alloc_ptr, count, 0.0f);
                                buf.assign_cpu(count, 0.0f);
                                return true;
                            };
                            clear_b4_bufs();
                            if (!alloc_one(b.lm_x_in_buf, 4u * H) ||
                                !alloc_one(b.lm_x_out_buf, 4u * H) ||
                                !alloc_one(b.lm_mask_buf, 4u * (detected_max_seq + 1u))) {
                                return false;
                            }
                            if (has_rope) {
                                if (!alloc_one(b.lm_cos_buf, 4u * HD) ||
                                    !alloc_one(b.lm_sin_buf, 4u * HD)) {
                                    return false;
                                }
                            }
                            b.lm_k_in_bufs.resize(L);
                            b.lm_v_in_bufs.resize(L);
                            b.lm_k_out_bufs.resize(L);
                            b.lm_v_out_bufs.resize(L);
                            for (uint32_t li = 0; li < L; ++li) {
                                if (!alloc_one(b.lm_k_in_bufs[li], 4u * kv_in_elems) ||
                                    !alloc_one(b.lm_v_in_bufs[li], 4u * kv_in_elems) ||
                                    !alloc_one(b.lm_k_out_bufs[li], 4u * kv_out_elems) ||
                                    !alloc_one(b.lm_v_out_bufs[li], 4u * kv_out_elems)) {
                                    return false;
                                }
                            }
                            return true;
                        };
                        bool use_shared_for_b4 = false;
                        if (h->shared_alloc != nullptr) {
                            if (alloc_b4_bufs(h->shared_alloc)) {
                                use_shared_for_b4 = true;
                            } else {
                                VOICE_QNN_LOGW("%s: QnnHtpShared B4 buffer allocation failed; falling back to CPU buffers for B4",
                                               sg.c_str());
                                alloc_b4_bufs(nullptr);
                            }
                        } else {
                            alloc_b4_bufs(nullptr);
                        }
                        const OrtMemoryInfo* b4_mem_info =
                            use_shared_for_b4 ? shared_mem_info_ptr : static_cast<const OrtMemoryInfo*>(h->mem_info);

                        LmIoBindingTarget target{};
                        target.x_in_buf = &b.lm_x_in_buf;
                        target.x_out_buf = &b.lm_x_out_buf;
                        target.mask_buf = &b.lm_mask_buf;
                        target.cos_buf = &b.lm_cos_buf;
                        target.sin_buf = &b.lm_sin_buf;
                        target.k_in_bufs = &b.lm_k_in_bufs;
                        target.v_in_bufs = &b.lm_v_in_bufs;
                        target.k_out_bufs = &b.lm_k_out_bufs;
                        target.v_out_bufs = &b.lm_v_out_bufs;
                        target.in_name_strs = &b.lm_in_name_strs;
                        target.in_names = &b.lm_in_names;
                        target.in_tensors = &b.lm_in_tensors;
                        target.out_name_strs = &b.lm_out_name_strs;
                        target.out_names = &b.lm_out_names;
                        target.out_tensors = &b.lm_out_tensors;

                        if (!bind_kv_session_io(
                                b4_in_descs, b4_out_descs, b4_mem_info, sg, "B4", b4_spec,
                                target, &b4_err)) {
                            VOICE_QNN_LOGW("%s: disabling B4 (%s)", sg.c_str(), b4_err.c_str());
                            h->b4.reset();
                        }
                    }
                } catch (...) {
                    VOICE_QNN_LOGW("%s: B4 buffer setup failed, keeping B1", sg.c_str());
                    h->b4.reset();
                }
            }
            // Bind optional weight-shared chunked prefill session directly to the SAME KV buffers.
            // Any prefill scratch allocation or binding error gracefully degrades to m=1-only.
            if (h->lm_pf16_session != nullptr) {
                try {
                    std::vector<voice_qnn::TensorDesc> pf_in_descs;
                    std::vector<voice_qnn::TensorDesc> pf_out_descs;
                    reflect_session_io(*h->lm_pf16_session, &pf_in_descs, &pf_out_descs);
                    voice_qnn::KvSpec pf_spec;
                    std::string pf_err;
                    if (!voice_qnn::infer_kv_spec(
                            pf_in_descs, pf_out_descs, /*expected_batch=*/1u, kMinLmMaxSeq,
                            kMaxLmMaxSeq, &pf_spec, &pf_err) ||
                        !voice_qnn::kv_sibling_compatible(
                            h->kv, pf_spec, /*require_seq_gt_1=*/true, /*expected_batch=*/1u)) {
                        VOICE_QNN_LOGW(
                            "voice_accel_open_v3(%s): incompatible prefill sibling (%s); continuing with m=1-only",
                            sg.c_str(), pf_err.c_str());
                        clear_lm_pf16_state(h.get());
                    } else {
                        const size_t S = pf_spec.seq_len;
                        h->kv_prefill_chunk = S;
                        const size_t pf_kv_out_elems = KV * S * HD;
                        // pf16 shares h->lm_{k,v}_in_bufs with primary LM, so it MUST use the same
                        // memory space (use_shared_for_lm / lm_mem_info).
                        OrtAllocator* pf_alloc = use_shared_for_lm ? static_cast<OrtAllocator*>(h->shared_alloc) : nullptr;
                        auto alloc_pf_one = [&](FloatBuf& buf, size_t count, float fill) -> bool {
                            if (pf_alloc != nullptr) return buf.try_assign_shared(pf_alloc, count, fill);
                            buf.assign_cpu(count, fill);
                            return true;
                        };
                        bool pf_alloc_ok =
                            alloc_pf_one(h->lm_pf16_x_in_buf, S * H, 0.0f) &&
                            alloc_pf_one(h->lm_pf16_x_out_buf, S * H, 0.0f) &&
                            alloc_pf_one(h->lm_pf16_mask_buf, S * (detected_max_seq + S), kLmMaskNeg);
                        if (pf_alloc_ok && has_rope) {
                            pf_alloc_ok =
                                alloc_pf_one(h->lm_pf16_cos_buf, S * HD, 1.0f) &&
                                alloc_pf_one(h->lm_pf16_sin_buf, S * HD, 0.0f);
                        }
                        if (pf_alloc_ok) {
                            h->lm_pf16_k_out_bufs.resize(L);
                            h->lm_pf16_v_out_bufs.resize(L);
                            for (uint32_t li = 0; li < L; ++li) {
                                if (!alloc_pf_one(h->lm_pf16_k_out_bufs[li], pf_kv_out_elems, 0.0f) ||
                                    !alloc_pf_one(h->lm_pf16_v_out_bufs[li], pf_kv_out_elems, 0.0f)) {
                                    pf_alloc_ok = false;
                                    break;
                                }
                            }
                        }
                        if (!pf_alloc_ok) {
                            VOICE_QNN_LOGW(
                                "voice_accel_open_v3(%s): QnnHtpShared prefill buffer allocation failed; continuing with m=1-only",
                                sg.c_str());
                            clear_lm_pf16_state(h.get());
                        } else {
                            LmIoBindingTarget pf_target{};
                            pf_target.x_in_buf = &h->lm_pf16_x_in_buf;
                            pf_target.x_out_buf = &h->lm_pf16_x_out_buf;
                            pf_target.mask_buf = &h->lm_pf16_mask_buf;
                            pf_target.cos_buf = &h->lm_pf16_cos_buf;
                            pf_target.sin_buf = &h->lm_pf16_sin_buf;
                            pf_target.k_in_bufs = &h->lm_k_in_bufs;
                            pf_target.v_in_bufs = &h->lm_v_in_bufs;
                            pf_target.k_out_bufs = &h->lm_pf16_k_out_bufs;
                            pf_target.v_out_bufs = &h->lm_pf16_v_out_bufs;
                            pf_target.in_name_strs = &h->lm_pf16_in_name_strs;
                            pf_target.in_names = &h->lm_pf16_in_names;
                            pf_target.in_tensors = &h->lm_pf16_in_tensors;
                            pf_target.out_name_strs = &h->lm_pf16_out_name_strs;
                            pf_target.out_names = &h->lm_pf16_out_names;
                            pf_target.out_tensors = &h->lm_pf16_out_tensors;

                            if (!bind_kv_session_io(
                                    pf_in_descs, pf_out_descs, lm_mem_info, sg, "pf LM", pf_spec,
                                    pf_target, &pf_err)) {
                                VOICE_QNN_LOGW(
                                    "voice_accel_open_v3(%s): prefill I/O binding failed (%s); continuing with m=1-only",
                                    sg.c_str(), pf_err.c_str());
                                clear_lm_pf16_state(h.get());
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    VOICE_QNN_LOGW(
                        "voice_accel_open_v3(%s): prefill scratch/I/O setup threw (%s); continuing with m=1-only",
                        sg.c_str(), e.what());
                    clear_lm_pf16_state(h.get());
                } catch (...) {
                    VOICE_QNN_LOGW(
                        "voice_accel_open_v3(%s): prefill scratch/I/O setup threw unknown exception; continuing with m=1-only",
                        sg.c_str());
                    clear_lm_pf16_state(h.get());
                }
            }
            h->static_batch = h->b4 ? 4u : 1u;
        } else {
            // Unexpected sibling sessions on a stateless graph are ignored/closed cleanly.
            h->b4.reset();
            clear_lm_pf16_state(h.get());

            std::string plan_err;
            if (!voice_qnn::build_stateless_plan(
                    in_descs, out_descs, kMaxBatch, &h->stateless_plan, &plan_err)) {
                set_global_error("voice_accel_open_v3(" + sg + "): " + plan_err);
                return VOICE_ACCEL_ERR_INVALID;
            }
            h->static_batch = h->stateless_plan.static_batch;

            const size_t n_in = h->stateless_plan.inputs.size();
            const size_t n_out = h->stateless_plan.outputs.size();
            auto alloc_stateless_bufs = [&](OrtAllocator* alloc_ptr) -> bool {
                const bool use_shared = (alloc_ptr != nullptr);
                auto alloc_one = [&](FloatBuf& buf, size_t count) -> bool {
                    if (use_shared) return buf.try_assign_shared(alloc_ptr, count, 0.0f);
                    buf.assign_cpu(count, 0.0f);
                    return true;
                };
                h->stateless_in_bufs.clear();
                h->stateless_out_bufs.clear();
                h->stateless_in_bufs.resize(n_in);
                h->stateless_out_bufs.resize(n_out);
                for (size_t i = 0; i < n_in; ++i) {
                    if (!alloc_one(h->stateless_in_bufs[i], h->stateless_plan.inputs[i].numel)) {
                        return false;
                    }
                }
                for (size_t i = 0; i < n_out; ++i) {
                    if (!alloc_one(h->stateless_out_bufs[i], h->stateless_plan.outputs[i].numel)) {
                        return false;
                    }
                }
                return true;
            };

            bool use_shared_for_stateless = false;
            if (h->shared_alloc != nullptr) {
                if (alloc_stateless_bufs(h->shared_alloc)) {
                    use_shared_for_stateless = true;
                    shmem_active = true;
                } else {
                    VOICE_QNN_LOGW("%s: QnnHtpShared stateless buffer allocation failed; falling back to CPU buffers",
                                   sg.c_str());
                    shmem_fallback = true;
                    alloc_stateless_bufs(nullptr);
                }
            } else {
                alloc_stateless_bufs(nullptr);
            }
            const OrtMemoryInfo* stateless_mem_info =
                use_shared_for_stateless ? shared_mem_info_ptr : static_cast<const OrtMemoryInfo*>(h->mem_info);

            h->stateless_in_names.resize(n_in);
            h->stateless_in_tensors.reserve(n_in);
            h->scratch_in_map.resize(n_in);
            h->scratch_in_copy.resize(n_in);
            for (size_t i = 0; i < n_in; ++i) {
                const auto& slot = h->stateless_plan.inputs[i];
                h->stateless_in_names[i] = slot.name.c_str();
                h->stateless_in_tensors.push_back(Ort::Value::CreateTensor<float>(
                    stateless_mem_info,
                    h->stateless_in_bufs[i].data(),
                    h->stateless_in_bufs[i].size(),
                    slot.shape.data(),
                    slot.shape.size()));
            }

            h->stateless_out_names.resize(n_out);
            h->stateless_out_tensors.reserve(n_out);
            h->scratch_out_map.resize(n_out);
            h->scratch_out_copy.resize(n_out);
            for (size_t i = 0; i < n_out; ++i) {
                const auto& slot = h->stateless_plan.outputs[i];
                h->stateless_out_names[i] = slot.name.c_str();
                h->stateless_out_tensors.push_back(Ort::Value::CreateTensor<float>(
                    stateless_mem_info,
                    h->stateless_out_bufs[i].data(),
                    h->stateless_out_bufs[i].size(),
                    slot.shape.data(),
                    slot.shape.size()));
            }
        }

        const char* shmem_status = qnn_env.disable_shmem ? "off" : (shmem_active ? "on" : "fallback");
        (void)shmem_fallback;
        VOICE_QNN_LOGI("opened %s on qnn-htp-v%u (batch=%u, pf=%s, shmem=%s, rpc_lat=%s, graph=%s)",
                       sg.c_str(),
                       static_cast<unsigned>(probed_arch),
                       static_cast<unsigned>(h->static_batch),
                       (h->lm_pf16_session != nullptr) ? "on" : "off",
                       shmem_status,
                       qnn_env.rpc_latency_log.c_str(),
                       load_path.c_str());
        *out_handle = h.release();
        set_global_error_cstr("");
        return VOICE_ACCEL_OK;
    } catch (const std::exception& e) {
        VOICE_QNN_LOGW("voice_accel_open_v3: %s", e.what());
        set_global_error_cstr(e.what());
        return VOICE_ACCEL_ERR_RUNTIME;
    } catch (...) {
        VOICE_QNN_LOGW("voice_accel_open_v3: unknown C++ exception");
        set_global_error_cstr("voice_accel_open_v3: unknown C++ exception");
        return VOICE_ACCEL_ERR_RUNTIME;
    }
}

VOICE_PLUGIN_EXPORT int32_t voice_accel_run_v3(
    void*                      handle,
    const VoiceAccelRunParams* params,
    const VoiceTensorIn*       inputs,  uint32_t n_in,
    const VoiceTensorOut*      outputs, uint32_t n_out
) {
    QnnPluginHandle* h = static_cast<QnnPluginHandle*>(handle);
    try {
        if (handle == nullptr || params == nullptr || inputs == nullptr || outputs == nullptr) {
            set_global_error_cstr("voice_accel_run_v3: NULL argument");
            return VOICE_ACCEL_ERR_INVALID;
        }
        if (params->flags != 0u ||
            params->reserved[0] != 0u || params->reserved[1] != 0u ||
            params->reserved[2] != 0u || params->reserved[3] != 0u) {
            return set_handle_error_cstr(h, VOICE_ACCEL_ERR_INVALID, "voice_accel_run_v3: non-zero params.flags/reserved");
        }
        if (resolve_perf_mode(params->perf_hint) == nullptr) {
            return set_handle_error(
                h, VOICE_ACCEL_ERR_INVALID,
                "voice_accel_run_v3: invalid perf_hint=" + std::to_string(params->perf_hint));
        }
        if (h->mode == voice_qnn::ExecMode::KvStateful) {
            if (params->batch_size == 4u) return run_lm_batch(h, params, inputs, n_in, outputs, n_out);
            return run_lm_shard(h, params, inputs, n_in, outputs, n_out);
        }
        return run_stateless(h, params, inputs, n_in, outputs, n_out);
    } catch (const std::exception& e) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, e.what());
    } catch (...) {
        return set_handle_error_cstr(h, VOICE_ACCEL_ERR_RUNTIME, "voice_accel_run_v3: unknown C++ exception");
    }
}

VOICE_PLUGIN_EXPORT void voice_accel_close_v3(void* handle) {
    try {
        if (handle == nullptr) return;
        auto* h = static_cast<QnnPluginHandle*>(handle);
        delete h;
    } catch (...) {
    }
}

VOICE_PLUGIN_EXPORT const char* voice_accel_last_error_v3(void* handle) {
    if (handle != nullptr) {
        auto* h = static_cast<QnnPluginHandle*>(handle);
        return h->last_error;
    }
    return g_last_error;
}

}  // extern "C"
