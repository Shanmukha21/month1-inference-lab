// CPU inference core for Llama-architecture models (AVX2 + FMA).
//
// One call to eng_forward() runs a mixed batch: any number of prompt and decode
// tokens from any number of sequences. Each token carries its position and the block
// table of its sequence, so the scheduler can compose batches freely.
//
// Invariant: every output value is accumulated in a fixed order that does not depend on
// the other tokens in the batch, on the thread count, or on which kernel shape handled
// it. Results are therefore bit-identical however requests are batched. Keep it that way
// when editing a kernel; tests/test_engine_core.py checks it.

#include <cpuid.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int kBlockTokens = 64;  // positions per KV block; 8 AVX2 registers of scores
constexpr int kGroup = 32;        // input columns that share one int8 scale
constexpr int kTileTokens = 8;    // most tokens that attend together
constexpr int kQ8Panel = 8;       // output rows per int8 panel (one register of int32)
constexpr int kF32Panel = 16;     // output rows per fp32 panel (two registers)
constexpr size_t kAlign = 64;

constexpr int round_up(int n, int multiple) { return (n + multiple - 1) / multiple * multiple; }

// Zero-initialized, 64-byte aligned storage. calloc leaves large allocations untouched
// by the process until first use, so an oversized KV cache costs little up front.
template <class T>
class Buffer {
public:
    Buffer() = default;
    explicit Buffer(size_t count) : raw_(std::calloc(count * sizeof(T) + kAlign, 1)) {
        if (!raw_) throw std::bad_alloc();
        const auto address = reinterpret_cast<uintptr_t>(raw_.get());
        data_ = reinterpret_cast<T*>((address + kAlign - 1) / kAlign * kAlign);
    }
    T* get() const { return data_; }
    explicit operator bool() const { return data_ != nullptr; }

private:
    struct Free {
        void operator()(void* p) const { std::free(p); }
    };
    std::unique_ptr<void, Free> raw_;
    T* data_ = nullptr;
};

// ---------------------------------------------------------------------------
// Thread team. One fork per forward pass; inside it, loops are separated by spin
// barriers because a forward pass has hundreds of parallel sections of a few
// microseconds each, far too short to put threads to sleep in between.
// ---------------------------------------------------------------------------

class Team {
public:
    explicit Team(int size) : size_(size) {
        for (int i = 1; i < size_; ++i) threads_.emplace_back([this, i] { worker(i); });
    }
    ~Team() {
        stop_ = true;
        publish(size_);
        for (auto& thread : threads_) thread.join();
    }
    int size() const { return size_; }
    int active() const { return active_; }

    // Runs body() on `active` threads, including the caller, and returns when all are done.
    template <class Body>
    void run(int active, Body& body) {
        active_ = active;
        if (active == 1) return body();
        call_ = [](void* context) { (*static_cast<Body*>(context))(); };
        context_ = &body;
        publish(active);
        body();
        barrier();
    }

    // Splits [0, count) into chunks that threads claim as they become free, then waits
    // for all of them. Every thread in run() must reach the same loops in order.
    template <class Work>
    void loop(int count, int grain, Work&& work) {
        if (active_ == 1) return work(0, count);
        for (;;) {
            const int begin = next_.fetch_add(grain, std::memory_order_relaxed);
            if (begin >= count) break;
            work(begin, std::min(begin + grain, count));
        }
        barrier();
    }

private:
    static constexpr int kSpinsBeforeYield = 4000;
    static constexpr int kSpinsBeforeSleep = 20000;

    // A ticket holds a run number and that run's thread count in one word, so a worker
    // that sat out earlier runs always sees a matching pair.
    void publish(int active) {
        bool sleeping;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ticket_.store(((ticket_.load(std::memory_order_relaxed) >> 16) + 1) << 16 | static_cast<uint64_t>(active),
                          std::memory_order_release);
            sleeping = sleepers_ > 0;
        }
        if (sleeping) wake_.notify_all();
    }

    void barrier() {
        // Read everything about this run before arriving. Once the last thread arrives, the
        // caller may already be starting another run with a different thread count.
        const int last = active_ - 1;
        const unsigned phase = phase_.load(std::memory_order_relaxed);
        if (arrived_.fetch_add(1, std::memory_order_acq_rel) == last) {
            arrived_.store(0, std::memory_order_relaxed);
            next_.store(0, std::memory_order_relaxed);
            phase_.store(phase + 1, std::memory_order_release);
            return;
        }
        for (int spins = 0; phase_.load(std::memory_order_acquire) == phase; ++spins) {
            if (spins < kSpinsBeforeYield) _mm_pause();
            else std::this_thread::yield();
        }
    }

    void worker(int index) {
        uint64_t seen = 0;
        for (;;) {
            int spins = 0;
            uint64_t ticket;
            while ((ticket = ticket_.load(std::memory_order_acquire)) == seen && ++spins < kSpinsBeforeSleep) _mm_pause();
            if (ticket == seen) {
                std::unique_lock<std::mutex> lock(mutex_);
                ++sleepers_;
                wake_.wait(lock, [&] { return ticket_.load(std::memory_order_acquire) != seen; });
                --sleepers_;
                ticket = ticket_.load(std::memory_order_acquire);
            }
            seen = ticket;
            if (index >= static_cast<int>(ticket & 0xffff)) continue;
            if (stop_) return;
            call_(context_);
            barrier();
        }
    }

    const int size_;
    int active_ = 1;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_;
    int sleepers_ = 0;
    bool stop_ = false;
    void (*call_)(void*) = nullptr;
    void* context_ = nullptr;
    alignas(kAlign) std::atomic<uint64_t> ticket_{0};
    alignas(kAlign) std::atomic<int> next_{0};
    alignas(kAlign) std::atomic<int> arrived_{0};
    alignas(kAlign) std::atomic<unsigned> phase_{0};
};

// ---------------------------------------------------------------------------
// Vector maths
// ---------------------------------------------------------------------------

inline float sum8(__m256 v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}

inline float max8(__m256 v) {
    const __m128 four = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_max_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_max_ss(two, _mm_movehdup_ps(two)));
}

// exp(x), Cephes polynomial: about 2 ulp over the clamped range.
inline __m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    const __m256 one = _mm256_set1_ps(1.0f);
    y = _mm256_fmadd_ps(_mm256_mul_ps(x, x), y, _mm256_add_ps(x, one));
    const __m256i power = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(power));
}

// The helpers below take lengths padded to a multiple of 8.

void rms_norm(const float* x, const float* weight, int n, int padded, float eps, float* out) {
    __m256 squares = _mm256_setzero_ps();
    for (int i = 0; i < padded; i += 8) {
        const __m256 v = _mm256_load_ps(x + i);
        squares = _mm256_fmadd_ps(v, v, squares);
    }
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt(sum8(squares) / static_cast<float>(n) + eps));
    for (int i = 0; i < padded; i += 8)
        _mm256_store_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(x + i), scale), _mm256_load_ps(weight + i)));
}

void add_into(float* x, const float* y, int padded) {
    for (int i = 0; i < padded; i += 8)
        _mm256_store_ps(x + i, _mm256_add_ps(_mm256_load_ps(x + i), _mm256_load_ps(y + i)));
}

// SwiGLU: out = silu(gate) * up, with silu(x) = x / (1 + exp(-x)).
void swiglu(const float* gate, const float* up, int padded, float* out) {
    const __m256 one = _mm256_set1_ps(1.0f), sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < padded; i += 8) {
        const __m256 g = _mm256_load_ps(gate + i);
        const __m256 silu = _mm256_div_ps(g, _mm256_add_ps(one, exp8(_mm256_xor_ps(g, sign))));
        _mm256_store_ps(out + i, _mm256_mul_ps(silu, _mm256_load_ps(up + i)));
    }
}

// Softmax over the first n of `padded` scores; the padding becomes exactly zero.
void softmax(float* s, int n, int padded) {
    for (int i = n; i < padded; ++i) s[i] = -INFINITY;
    __m256 top = _mm256_set1_ps(-INFINITY);
    for (int i = 0; i < padded; i += 8) top = _mm256_max_ps(top, _mm256_loadu_ps(s + i));
    top = _mm256_set1_ps(max8(top));
    for (int i = 0; i < padded; i += 8) _mm256_storeu_ps(s + i, exp8(_mm256_sub_ps(_mm256_loadu_ps(s + i), top)));
    for (int i = n; i < padded; ++i) s[i] = 0.0f;
    __m256 total = _mm256_setzero_ps();
    for (int i = 0; i < padded; i += 8) total = _mm256_add_ps(total, _mm256_loadu_ps(s + i));
    const __m256 scale = _mm256_set1_ps(1.0f / sum8(total));
    for (int i = 0; i < padded; i += 8) _mm256_storeu_ps(s + i, _mm256_mul_ps(_mm256_loadu_ps(s + i), scale));
}

// ---------------------------------------------------------------------------
// Matrices, packed so that one panel of output rows is read front to back.
//
// fp32 panel: for each column, 16 weights (one per output row).
// int8 panel: for each group of 32 columns, 8 float scales (one per output row), then
//             8 steps of 32 bytes; a step holds 4 consecutive columns for 8 rows, the
//             layout _mm256_maddubs_epi16 + _mm256_madd_epi16 reduce to 8 int32 sums.
// ---------------------------------------------------------------------------

struct Matrix {
    int outputs = 0;
    int inputs = 0;  // padded to a multiple of kGroup
    bool quantized = false;
    Buffer<uint8_t> data;

    int panel_rows() const { return quantized ? kQ8Panel : kF32Panel; }
    int panels() const { return round_up(outputs, panel_rows()) / panel_rows(); }
    size_t panel_bytes() const {
        if (quantized) return static_cast<size_t>(inputs / kGroup) * (kQ8Panel * sizeof(float) + kQ8Panel * kGroup);
        return static_cast<size_t>(inputs) * kF32Panel * sizeof(float);
    }
    const uint8_t* panel(int i) const { return data.get() + i * panel_bytes(); }
};

Matrix pack(const float* rows, int outputs, int inputs, bool quantized) {
    Matrix m;
    m.outputs = outputs;
    m.inputs = round_up(inputs, kGroup);
    m.quantized = quantized;
    m.data = Buffer<uint8_t>(m.panel_bytes() * m.panels());
    for (int row = 0; row < outputs; ++row) {
        const float* source = rows + static_cast<size_t>(row) * inputs;
        uint8_t* panel = m.data.get() + row / m.panel_rows() * m.panel_bytes();
        const int lane = row % m.panel_rows();
        if (!quantized) {
            float* out = reinterpret_cast<float*>(panel);
            for (int col = 0; col < inputs; ++col) out[col * kF32Panel + lane] = source[col];
            continue;
        }
        for (int begin = 0; begin < inputs; begin += kGroup) {
            const int end = std::min(begin + kGroup, inputs);
            float peak = 0.0f;
            for (int col = begin; col < end; ++col) peak = std::max(peak, std::fabs(source[col]));
            const float scale = peak / 127.0f;
            const float inverse = peak > 0.0f ? 127.0f / peak : 0.0f;
            uint8_t* group = panel + begin / kGroup * (kQ8Panel * sizeof(float) + kQ8Panel * kGroup);
            reinterpret_cast<float*>(group)[lane] = scale;
            int8_t* weights = reinterpret_cast<int8_t*>(group + kQ8Panel * sizeof(float));
            for (int col = begin; col < end; ++col) {
                const int step = (col - begin) / 4, byte = (col - begin) % 4;
                weights[step * 32 + lane * 4 + byte] = static_cast<int8_t>(std::lrintf(source[col] * inverse));
            }
        }
    }
    return m;
}

// A batch of row vectors prepared as input for a matrix product.
struct Input {
    const float* values;
    int8_t* quantized;
    float* scales;
    int stride;

    void quantize(int row, int inputs) const {
        const float* x = values + static_cast<size_t>(row) * stride;
        int8_t* q = quantized + static_cast<size_t>(row) * stride;
        float* s = scales + static_cast<size_t>(row) * (stride / kGroup);
        const __m256 magnitude = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (int g = 0; g < inputs / kGroup; ++g, x += kGroup, q += kGroup) {
            const __m256 a = _mm256_load_ps(x), b = _mm256_load_ps(x + 8);
            const __m256 c = _mm256_load_ps(x + 16), d = _mm256_load_ps(x + 24);
            const float peak = max8(_mm256_max_ps(_mm256_max_ps(_mm256_and_ps(a, magnitude), _mm256_and_ps(b, magnitude)),
                                                  _mm256_max_ps(_mm256_and_ps(c, magnitude), _mm256_and_ps(d, magnitude))));
            s[g] = peak / 127.0f;
            const __m256 inverse = _mm256_set1_ps(peak > 0.0f ? 127.0f / peak : 0.0f);
            const __m256i ab = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, inverse)),
                                                  _mm256_cvtps_epi32(_mm256_mul_ps(b, inverse)));
            const __m256i cd = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(c, inverse)),
                                                  _mm256_cvtps_epi32(_mm256_mul_ps(d, inverse)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(q),
                               _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd), order));
        }
    }
};

// Multiplies one int8 panel by R input rows. |x| <= 127 and |w| <= 127, so the pair sums
// inside maddubs stay below 2 * 127 * 127 = 32258 and cannot saturate int16.
template <int R>
inline void q8_kernel(const uint8_t* panel, int groups, const int8_t* x, const float* scales, int stride,
                      float* out, int out_stride) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 total[R];
    for (int r = 0; r < R; ++r) total[r] = _mm256_setzero_ps();
    for (int g = 0; g < groups; ++g) {
        const __m256 weight_scale = _mm256_load_ps(reinterpret_cast<const float*>(panel));
        panel += kQ8Panel * sizeof(float);
        __m256i sums[R];
        for (int r = 0; r < R; ++r) sums[r] = _mm256_setzero_si256();
        for (int step = 0; step < kGroup / 4; ++step) {
            // maddubs needs one unsigned operand. Using |w| and moving its sign onto x lets
            // all rows share the abs; |x| with the sign on w would need one per row.
            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(panel));
            const __m256i magnitude = _mm256_abs_epi8(w);
            panel += 32;
            for (int r = 0; r < R; ++r) {
                int32_t four;
                std::memcpy(&four, x + static_cast<size_t>(r) * stride + g * kGroup + step * 4, 4);
                const __m256i v = _mm256_set1_epi32(four);
                const __m256i pairs = _mm256_maddubs_epi16(magnitude, _mm256_sign_epi8(v, w));
                sums[r] = _mm256_add_epi32(sums[r], _mm256_madd_epi16(pairs, ones));
            }
        }
        for (int r = 0; r < R; ++r) {
            const __m256 scale = _mm256_mul_ps(weight_scale, _mm256_set1_ps(scales[static_cast<size_t>(r) * (stride / kGroup) + g]));
            total[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[r]), scale, total[r]);
        }
    }
    for (int r = 0; r < R; ++r) _mm256_store_ps(out + static_cast<size_t>(r) * out_stride, total[r]);
}

// Multiplies P adjacent fp32 panels by R input rows. A single row uses four panels at
// once to keep enough independent sums in flight for both FMA units.
template <int R, int P>
inline void f32_kernel(const float* panel, int inputs, const float* x, int stride, float* out, int out_stride) {
    const size_t next = static_cast<size_t>(inputs) * kF32Panel;
    __m256 low[R * P], high[R * P];
    for (int i = 0; i < R * P; ++i) low[i] = high[i] = _mm256_setzero_ps();
    for (int col = 0; col < inputs; ++col) {
        for (int p = 0; p < P; ++p) {
            const __m256 a = _mm256_load_ps(panel + p * next + static_cast<size_t>(col) * kF32Panel);
            const __m256 b = _mm256_load_ps(panel + p * next + static_cast<size_t>(col) * kF32Panel + 8);
            for (int r = 0; r < R; ++r) {
                const __m256 v = _mm256_broadcast_ss(x + static_cast<size_t>(r) * stride + col);
                low[r * P + p] = _mm256_fmadd_ps(a, v, low[r * P + p]);
                high[r * P + p] = _mm256_fmadd_ps(b, v, high[r * P + p]);
            }
        }
    }
    for (int r = 0; r < R; ++r)
        for (int p = 0; p < P; ++p) {
            _mm256_store_ps(out + static_cast<size_t>(r) * out_stride + p * kF32Panel, low[r * P + p]);
            _mm256_store_ps(out + static_cast<size_t>(r) * out_stride + p * kF32Panel + 8, high[r * P + p]);
        }
}

// Computes panels [begin, end) of out = input * matrix^T for all rows.
void multiply(const Matrix& m, const Input& in, int rows, int begin, int end, float* out, int out_stride) {
    if (m.quantized) {
        const int groups = m.inputs / kGroup;
        for (int p = begin; p < end; ++p) {
            const uint8_t* panel = m.panel(p);
            const auto run = [&](auto count, int r) {
                q8_kernel<decltype(count)::value>(panel, groups, in.quantized + static_cast<size_t>(r) * in.stride,
                                                  in.scales + static_cast<size_t>(r) * (in.stride / kGroup), in.stride,
                                                  out + static_cast<size_t>(r) * out_stride + p * kQ8Panel, out_stride);
            };
            int r = 0;
            for (; r + 4 <= rows; r += 4) run(std::integral_constant<int, 4>{}, r);
            if (rows - r == 3) run(std::integral_constant<int, 3>{}, r);
            if (rows - r == 2) run(std::integral_constant<int, 2>{}, r);
            if (rows - r == 1) run(std::integral_constant<int, 1>{}, r);
        }
        return;
    }
    const auto run = [&](auto row_count, auto panel_count, int r, int p) {
        f32_kernel<decltype(row_count)::value, decltype(panel_count)::value>(
            reinterpret_cast<const float*>(m.panel(p)), m.inputs, in.values + static_cast<size_t>(r) * in.stride,
            in.stride, out + static_cast<size_t>(r) * out_stride + p * kF32Panel, out_stride);
    };
    const std::integral_constant<int, 1> one;
    int p = begin;
    if (rows == 1)
        for (; p + 4 <= end; p += 4) run(one, std::integral_constant<int, 4>{}, 0, p);
    for (; p < end; ++p) {
        int r = 0;
        for (; r + 6 <= rows; r += 6) run(std::integral_constant<int, 6>{}, one, r, p);
        for (; r + 2 <= rows; r += 2) run(std::integral_constant<int, 2>{}, one, r, p);
        if (r < rows) run(one, one, r, p);
    }
}

// Adds sum(weight[p] * values[p]) over n positions into out, N registers at a time.
template <int N>
inline void mix_values(const float* weight, const float* values, int n, int stride, float* out) {
    __m256 sum[N];
    for (int i = 0; i < N; ++i) sum[i] = _mm256_load_ps(out + i * 8);
    for (int p = 0; p < n; ++p) {
        const __m256 w = _mm256_broadcast_ss(weight + p);
        for (int i = 0; i < N; ++i)
            sum[i] = _mm256_fmadd_ps(w, _mm256_load_ps(values + static_cast<size_t>(p) * stride + i * 8), sum[i]);
    }
    for (int i = 0; i < N; ++i) _mm256_store_ps(out + i * 8, sum[i]);
}

}  // namespace

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

struct EngineConfig {
    int32_t vocab, dim, layers, heads, kv_heads, head_dim, ffn;
    int32_t max_positions, blocks, max_batch, max_outputs, threads, quantized;
    float norm_eps, rope_theta;
};

struct SampleParams {
    float temperature;  // 0 selects the most likely token
    float top_p;
    int32_t top_k;      // 0 disables the limit
    float uniform;      // in [0, 1); supplied by the caller so runs can be reproduced
};

// Must match TENSORS in engine/_native.py.
enum Tensor { kEmbedding, kFinalNorm, kHead, kAttnNorm, kQuery, kKey, kValue, kOutput, kFfnNorm, kGate, kUp, kDown };

struct Engine {
    struct Layer {
        Buffer<float> attn_norm, ffn_norm;
        Matrix query, key, value, output, gate, up, down;
    };

    const EngineConfig c;
    const int dim_pad, ffn_pad, attn_pad, kv_pad, vocab_pad;
    Team team;
    Buffer<float> embedding, final_norm;
    Matrix head;
    std::vector<Layer> layers;
    Buffer<float> rope_cos, rope_sin;
    Buffer<float> kv;
    const size_t kv_plane;  // floats in the keys (or values) of one block, layer and head

    // Per-token scratch space.
    Buffer<float> x, hidden, projected, query, key, value, attended, gate, up, activated;
    Buffer<int8_t> quantized;
    Buffer<float> scales;
    Buffer<float> logits;

    explicit Engine(const EngineConfig& config)
        : c(config),
          dim_pad(round_up(c.dim, kGroup)),
          ffn_pad(round_up(c.ffn, kGroup)),
          attn_pad(round_up(c.heads * c.head_dim, kGroup)),
          kv_pad(round_up(c.kv_heads * c.head_dim, kGroup)),
          vocab_pad(round_up(c.vocab, kGroup)),
          team(c.threads),
          layers(c.layers),
          kv_plane(static_cast<size_t>(c.head_dim) * kBlockTokens) {
        const size_t batch = c.max_batch;
        const int half = c.head_dim / 2;
        rope_cos = Buffer<float>(static_cast<size_t>(c.max_positions) * half);
        rope_sin = Buffer<float>(static_cast<size_t>(c.max_positions) * half);
        for (int position = 0; position < c.max_positions; ++position)
            for (int i = 0; i < half; ++i) {
                const double angle = position / std::pow(static_cast<double>(c.rope_theta), 2.0 * i / c.head_dim);
                rope_cos.get()[position * half + i] = static_cast<float>(std::cos(angle));
                rope_sin.get()[position * half + i] = static_cast<float>(std::sin(angle));
            }
        kv = Buffer<float>(kv_block_floats() * c.blocks);
        x = Buffer<float>(batch * dim_pad);
        hidden = Buffer<float>(batch * dim_pad);
        projected = Buffer<float>(batch * dim_pad);
        query = Buffer<float>(batch * attn_pad);
        attended = Buffer<float>(batch * attn_pad);
        key = Buffer<float>(batch * kv_pad);
        value = Buffer<float>(batch * kv_pad);
        gate = Buffer<float>(batch * ffn_pad);
        up = Buffer<float>(batch * ffn_pad);
        activated = Buffer<float>(batch * ffn_pad);
        const size_t widest = std::max({dim_pad, ffn_pad, attn_pad});
        quantized = Buffer<int8_t>(batch * widest);
        scales = Buffer<float>(batch * widest / kGroup);
        logits = Buffer<float>(static_cast<size_t>(c.max_outputs) * vocab_pad);
    }

    size_t kv_block_floats() const { return kv_plane * 2 * c.kv_heads * c.layers; }

    // Keys are stored by dimension, [head_dim][64 positions], so 64 scores are computed
    // at once without horizontal sums. Values are stored by position, [64][head_dim].
    float* keys(int block, int layer, int head_index) const {
        return kv.get() + kv_block_floats() * block + kv_plane * 2 * (static_cast<size_t>(layer) * c.kv_heads + head_index);
    }
    float* values(int block, int layer, int head_index) const { return keys(block, layer, head_index) + kv_plane; }

    bool load(int tensor, int layer, const float* data) {
        const bool q = c.quantized != 0;
        const int attn = c.heads * c.head_dim, kv_dim = c.kv_heads * c.head_dim;
        const auto padded = [](const float* source, int rows, int columns) {
            const int stride = round_up(columns, kGroup);
            Buffer<float> out(static_cast<size_t>(rows) * stride);
            for (int r = 0; r < rows; ++r)
                std::memcpy(out.get() + static_cast<size_t>(r) * stride, source + static_cast<size_t>(r) * columns, columns * sizeof(float));
            return out;
        };
        if (tensor >= kAttnNorm && (layer < 0 || layer >= c.layers)) return false;
        switch (tensor) {
            case kEmbedding: embedding = padded(data, c.vocab, c.dim); return true;
            case kFinalNorm: final_norm = padded(data, 1, c.dim); return true;
            case kHead: head = pack(data, c.vocab, c.dim, q); return true;
            case kAttnNorm: layers[layer].attn_norm = padded(data, 1, c.dim); return true;
            case kQuery: layers[layer].query = pack(data, attn, c.dim, q); return true;
            case kKey: layers[layer].key = pack(data, kv_dim, c.dim, q); return true;
            case kValue: layers[layer].value = pack(data, kv_dim, c.dim, q); return true;
            case kOutput: layers[layer].output = pack(data, c.dim, attn, q); return true;
            case kFfnNorm: layers[layer].ffn_norm = padded(data, 1, c.dim); return true;
            case kGate: layers[layer].gate = pack(data, c.ffn, c.dim, q); return true;
            case kUp: layers[layer].up = pack(data, c.ffn, c.dim, q); return true;
            case kDown: layers[layer].down = pack(data, c.dim, c.ffn, q); return true;
            default: return false;
        }
    }

    bool complete() const {
        if (!embedding || !final_norm || !head.data) return false;
        for (const Layer& l : layers)
            if (!l.attn_norm || !l.ffn_norm || !l.query.data || !l.key.data || !l.value.data || !l.output.data ||
                !l.gate.data || !l.up.data || !l.down.data)
                return false;
        return true;
    }

    Input input(const Buffer<float>& source, int stride) const {
        return Input{source.get(), quantized.get(), scales.get(), stride};
    }

    // Multiplies the same input by one or more matrices in a single parallel loop.
    void linear(const Input& in, int rows, std::initializer_list<std::pair<const Matrix*, float*>> products) {
        int panels = 0;
        for (const auto& product : products) panels += product.first->panels();
        const int grain = std::max(1, panels / (team.active() * 4));
        team.loop(panels, grain, [&](int begin, int end) {
            for (const auto& [matrix, out] : products) {
                const int count = matrix->panels();
                if (begin < count && end > 0)
                    multiply(*matrix, in, rows, std::max(begin, 0), std::min(end, count), out, round_up(matrix->outputs, kGroup));
                begin -= count;
                end -= count;
            }
        });
    }

    void rotate(float* v, int heads, int position) const {
        const int half = c.head_dim / 2;
        const float* cosine = rope_cos.get() + static_cast<size_t>(position) * half;
        const float* sine = rope_sin.get() + static_cast<size_t>(position) * half;
        for (int h = 0; h < heads; ++h, v += c.head_dim)
            for (int i = 0; i < half; ++i) {
                const float a = v[i], b = v[i + half];
                v[i] = a * cosine[i] - b * sine[i];
                v[i + half] = b * cosine[i] + a * sine[i];
            }
    }

    void store(int token, int layer, int position, const int32_t* table) const {
        const int block = table[position / kBlockTokens], slot = position % kBlockTokens;
        for (int h = 0; h < c.kv_heads; ++h) {
            const float* k = key.get() + static_cast<size_t>(token) * kv_pad + h * c.head_dim;
            const float* v = value.get() + static_cast<size_t>(token) * kv_pad + h * c.head_dim;
            float* key_plane = keys(block, layer, h);
            for (int d = 0; d < c.head_dim; ++d) key_plane[d * kBlockTokens + slot] = k[d];
            std::memcpy(values(block, layer, h) + static_cast<size_t>(slot) * c.head_dim, v, c.head_dim * sizeof(float));
        }
    }

    struct Batch {
        int tokens;
        const int32_t *ids, *positions, *sequence, *tables;
        int table_width;
        int outputs;
        const int32_t* output_rows;
        const SampleParams* params;
        int32_t* sampled;
        float* logprobs;
        float* logits;

        const int32_t* table(int token) const { return tables + static_cast<size_t>(sequence[token]) * table_width; }
    };

    // Attention for tokens [begin, end) and the query heads [first_head, last_head), which
    // must share one key/value head. A long history does not fit in the CPU caches, so each
    // block is read once and used by every query in the group before moving to the next.
    // Each query still adds its terms in the same order, so grouping never changes the result.
    void attend(const Batch& b, int layer, int begin, int end, int first_head, int last_head, std::vector<float>& scratch) const {
        const int kv_head = first_head / (c.heads / c.kv_heads), heads = last_head - first_head;
        const int longest = *std::max_element(b.positions + begin, b.positions + end) + 1;
        // The extra floats keep rows from lining up on the same few cache sets.
        const size_t stride = round_up(longest, kBlockTokens) + 80;
        if (scratch.size() < stride * (end - begin) * heads) scratch.resize(stride * (end - begin) * heads);
        const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(c.head_dim)));

        // Calls work(token, head, scores) for every query that can see position `start`.
        const auto each_query = [&](int start, auto&& work) {
            for (int t = begin; t < end; ++t)
                if (b.positions[t] >= start)
                    for (int h = 0; h < heads; ++h)
                        work(t, first_head + h, scratch.data() + stride * (static_cast<size_t>(t - begin) * heads + h));
        };

        for (int start = 0; start < longest; start += kBlockTokens)
            each_query(start, [&](int t, int head_index, float* scores) {
                const float* q = query.get() + static_cast<size_t>(t) * attn_pad + head_index * c.head_dim;
                const float* k = keys(b.table(t)[start / kBlockTokens], layer, kv_head);
                __m256 sum[8];
                for (auto& s : sum) s = _mm256_setzero_ps();
                for (int d = 0; d < c.head_dim; ++d) {
                    const __m256 v = _mm256_broadcast_ss(q + d);
                    for (int i = 0; i < 8; ++i) sum[i] = _mm256_fmadd_ps(v, _mm256_load_ps(k + d * kBlockTokens + i * 8), sum[i]);
                }
                for (int i = 0; i < 8; ++i) _mm256_storeu_ps(scores + start + i * 8, _mm256_mul_ps(sum[i], scale));
            });

        const auto output = [&](int t, int head_index) { return attended.get() + static_cast<size_t>(t) * attn_pad + head_index * c.head_dim; };
        each_query(0, [&](int t, int head_index, float* scores) {
            const int length = b.positions[t] + 1;
            softmax(scores, length, round_up(length, kBlockTokens));
            std::memset(output(t, head_index), 0, c.head_dim * sizeof(float));
        });

        for (int start = 0; start < longest; start += kBlockTokens)
            each_query(start, [&](int t, int head_index, const float* scores) {
                const float* v = values(b.table(t)[start / kBlockTokens], layer, kv_head);
                float* out = output(t, head_index);
                const int n = std::min(kBlockTokens, b.positions[t] + 1 - start);
                int d = 0;
                for (; d + 64 <= c.head_dim; d += 64) mix_values<8>(scores + start, v + d, n, c.head_dim, out + d);
                for (; d < c.head_dim; d += 8) mix_values<1>(scores + start, v + d, n, c.head_dim, out + d);
            });
    }

    void forward(const Batch& batch) {
        auto body = [&] { forward_on_thread(batch); };
        // Reading the weights from RAM limits small batches, and extra threads only add
        // contention there. Larger batches reuse each weight and are limited by compute.
        // The threshold was measured with a 135M model on 8 cores (reports/engine.md).
        const bool memory_bound = batch.tokens <= 5;
        team.run(memory_bound ? (team.size() + 1) / 2 : team.size(), body);
    }

    void forward_on_thread(const Batch& b) {
        const int n = b.tokens;
        const auto row = [](const Buffer<float>& buffer, int r, int stride) { return buffer.get() + static_cast<size_t>(r) * stride; };
        const int grain = std::max(1, n / (team.active() * 4));
        const Input from_hidden = input(hidden, dim_pad), from_attention = input(attended, attn_pad),
                    from_activated = input(activated, ffn_pad);
        thread_local std::vector<float> scores;
        // Attention is split into groups of `tile` tokens and `heads_together` query heads:
        // large groups to reuse the cache, but enough of them to keep every thread busy.
        const int shared = c.heads / c.kv_heads;
        const int heads_together = 2 * n * c.kv_heads >= team.active() ? shared : 1;
        const int tile = std::clamp(n * c.kv_heads / (team.active() * 4), 1, kTileTokens);
        const int groups = (n + tile - 1) / tile, splits = c.heads / heads_together;

        for (int l = 0; l < c.layers; ++l) {
            const Layer& layer = layers[l];
            team.loop(n, grain, [&](int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    float* xt = row(x, t, dim_pad);
                    if (l == 0) std::memcpy(xt, row(embedding, b.ids[t], dim_pad), dim_pad * sizeof(float));
                    else add_into(xt, row(projected, t, dim_pad), dim_pad);
                    rms_norm(xt, layer.attn_norm.get(), c.dim, dim_pad, c.norm_eps, row(hidden, t, dim_pad));
                    if (c.quantized) from_hidden.quantize(t, dim_pad);
                }
            });
            linear(from_hidden, n, {{&layer.query, query.get()}, {&layer.key, key.get()}, {&layer.value, value.get()}});
            team.loop(n, grain, [&](int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    rotate(row(query, t, attn_pad), c.heads, b.positions[t]);
                    rotate(row(key, t, kv_pad), c.kv_heads, b.positions[t]);
                    store(t, l, b.positions[t], b.table(t));
                }
            });
            team.loop(groups * splits, 1, [&](int begin, int end) {
                for (int i = begin; i < end; ++i) {
                    const int first = i / splits * tile, head_index = i % splits * heads_together;
                    attend(b, l, first, std::min(first + tile, n), head_index, head_index + heads_together, scores);
                }
            });
            if (c.quantized)
                team.loop(n, grain, [&](int begin, int end) {
                    for (int t = begin; t < end; ++t) from_attention.quantize(t, attn_pad);
                });
            linear(from_attention, n, {{&layer.output, projected.get()}});
            team.loop(n, grain, [&](int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    add_into(row(x, t, dim_pad), row(projected, t, dim_pad), dim_pad);
                    rms_norm(row(x, t, dim_pad), layer.ffn_norm.get(), c.dim, dim_pad, c.norm_eps, row(hidden, t, dim_pad));
                    if (c.quantized) from_hidden.quantize(t, dim_pad);
                }
            });
            linear(from_hidden, n, {{&layer.gate, gate.get()}, {&layer.up, up.get()}});
            team.loop(n, grain, [&](int begin, int end) {
                for (int t = begin; t < end; ++t) {
                    swiglu(row(gate, t, ffn_pad), row(up, t, ffn_pad), ffn_pad, row(activated, t, ffn_pad));
                    if (c.quantized) from_activated.quantize(t, ffn_pad);
                }
            });
            linear(from_activated, n, {{&layer.down, projected.get()}});
        }

        // Only rows that need a next token go through the final norm and the vocabulary.
        if (b.outputs == 0) return;
        team.loop(b.outputs, 1, [&](int begin, int end) {
            for (int o = begin; o < end; ++o) {
                float* xt = row(x, b.output_rows[o], dim_pad);
                add_into(xt, row(projected, b.output_rows[o], dim_pad), dim_pad);
                rms_norm(xt, final_norm.get(), c.dim, dim_pad, c.norm_eps, row(hidden, o, dim_pad));
                if (c.quantized) from_hidden.quantize(o, dim_pad);
            }
        });
        linear(from_hidden, b.outputs, {{&head, logits.get()}});
        team.loop(b.outputs, 1, [&](int begin, int end) {
            for (int o = begin; o < end; ++o) {
                float* scores_out = row(logits, o, vocab_pad);
                if (b.logits) std::memcpy(b.logits + static_cast<size_t>(o) * c.vocab, scores_out, c.vocab * sizeof(float));
                b.sampled[o] = sample(scores_out, b.params[o], &b.logprobs[o]);
            }
        });
    }

    // Overwrites scores. The log-probability reported is the model's own, before
    // temperature and the top-k/top-p limits.
    int32_t sample(float* scores, const SampleParams& p, float* logprob) const {
        const int n = c.vocab;
        for (int i = n; i < vocab_pad; ++i) scores[i] = -INFINITY;
        __m256 highest = _mm256_load_ps(scores);
        for (int i = 8; i < vocab_pad; i += 8) highest = _mm256_max_ps(highest, _mm256_load_ps(scores + i));
        const float top = max8(highest);
        int best = 0;
        while (best < n - 1 && scores[best] != top) ++best;

        const auto exponentials = [&](float inverse_temperature, float* out) {
            const __m256 peak = _mm256_set1_ps(top), factor = _mm256_set1_ps(inverse_temperature);
            __m256d total = _mm256_setzero_pd();
            for (int i = 0; i < vocab_pad; i += 8) {
                const __m256 e = exp8(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(scores + i), peak), factor));
                if (out) _mm256_store_ps(out + i, e);
                total = _mm256_add_pd(total, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(e)),
                                                           _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1))));
            }
            alignas(32) double lanes[4];
            _mm256_store_pd(lanes, total);
            return lanes[0] + lanes[1] + lanes[2] + lanes[3];
        };
        const double log_total = std::log(exponentials(1.0f, nullptr));
        const auto finish = [&](int token, float score) {
            *logprob = static_cast<float>(score - top - log_total);
            return token;
        };
        if (p.temperature <= 0.0f) return finish(best, top);

        thread_local Buffer<float> weights;
        thread_local int capacity = 0;
        if (capacity < vocab_pad) {
            weights = Buffer<float>(vocab_pad);
            capacity = vocab_pad;
        }
        float* w = weights.get();
        double total = exponentials(1.0f / p.temperature, w);

        const bool limited = (p.top_k > 0 && p.top_k < n) || p.top_p < 1.0f;
        if (!limited) {
            double target = p.uniform * total;
            for (int i = 0; i < n; ++i)
                if ((target -= w[i]) < 0.0) return finish(i, scores[i]);
            return finish(best, top);
        }

        thread_local std::vector<int32_t> order;
        order.clear();
        const auto likelier = [w](int a, int b) { return w[a] != w[b] ? w[a] > w[b] : a < b; };
        // A token below this weight cannot be in the top-p set: all such tokens together
        // hold less than 1 - top_p of the mass. It keeps the sort short.
        const double floor = p.top_p < 1.0f ? (1.0 - p.top_p) * total / n : 0.0;
        for (int i = 0; i < n; ++i)
            if (w[i] >= floor) order.push_back(i);
        if (order.empty()) return finish(best, top);
        if (p.top_k > 0 && p.top_k < static_cast<int>(order.size())) {
            std::nth_element(order.begin(), order.begin() + p.top_k, order.end(), likelier);
            order.resize(p.top_k);
        }
        std::sort(order.begin(), order.end(), likelier);
        if (p.top_k > 0) {  // top-p applies to what top-k kept
            total = 0.0;
            for (int i : order) total += w[i];
        }
        double kept = 0.0;
        size_t count = 0;
        while (count < order.size()) {
            kept += w[order[count++]];
            if (kept >= p.top_p * total) break;
        }
        double target = p.uniform * kept;
        for (size_t i = 0; i < count; ++i)
            if ((target -= w[order[i]]) < 0.0) return finish(order[i], scores[order[i]]);
        return finish(order[count - 1], scores[order[count - 1]]);
    }
};

// ---------------------------------------------------------------------------
// C interface (called from engine/_native.py)
// ---------------------------------------------------------------------------

// Reads CPUID directly: __builtin_cpu_supports reports no AVX2 at all inside a DLL built
// with zig 0.17. Also checks that the operating system saves the AVX registers.
EXPORT int32_t eng_cpu_supported() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    const bool fma = c & (1u << 12), xsave = c & (1u << 27);
    if (!fma || !xsave || (_xgetbv(0) & 6) != 6) return 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b >> 5) & 1;  // AVX2
}

EXPORT int32_t eng_block_tokens() { return kBlockTokens; }

EXPORT Engine* eng_create(const EngineConfig* config) {
    const EngineConfig& c = *config;
    if (std::min({c.vocab, c.dim, c.layers, c.heads, c.kv_heads, c.head_dim, c.ffn, c.max_positions, c.blocks,
                  c.max_batch, c.max_outputs, c.threads}) < 1 ||
        c.threads > 256 ||
        c.head_dim % 8 != 0 || c.heads % c.kv_heads != 0 || c.max_outputs > c.max_batch)
        return nullptr;
    try {
        return new Engine(c);
    } catch (const std::exception&) {
        return nullptr;
    }
}

EXPORT void eng_destroy(Engine* engine) { delete engine; }

EXPORT int32_t eng_load(Engine* engine, int32_t tensor, int32_t layer, const float* data) {
    try {
        return engine->load(tensor, layer, data) ? 0 : -1;
    } catch (const std::exception&) {
        return -1;
    }
}

EXPORT int32_t eng_ready(const Engine* engine) { return engine->complete(); }

// Returns 0, or -1 if any argument is out of range (nothing is computed in that case).
EXPORT int32_t eng_forward(Engine* engine, int32_t tokens, const int32_t* ids, const int32_t* positions,
                           const int32_t* sequence, int32_t sequences, const int32_t* tables, int32_t table_width,
                           int32_t outputs, const int32_t* output_rows, const SampleParams* params, int32_t* sampled,
                           float* logprobs, float* logits) {
    const EngineConfig& c = engine->c;
    if (tokens < 1 || tokens > c.max_batch || outputs < 0 || outputs > c.max_outputs || !engine->complete()) return -1;
    for (int t = 0; t < tokens; ++t) {
        if (ids[t] < 0 || ids[t] >= c.vocab || positions[t] < 0 || positions[t] >= c.max_positions ||
            sequence[t] < 0 || sequence[t] >= sequences || positions[t] / kBlockTokens >= table_width)
            return -1;
        const int32_t* table = tables + static_cast<size_t>(sequence[t]) * table_width;
        for (int i = 0; i <= positions[t] / kBlockTokens; ++i)
            if (table[i] < 0 || table[i] >= c.blocks) return -1;
    }
    for (int o = 0; o < outputs; ++o)
        if (output_rows[o] < 0 || output_rows[o] >= tokens || (o > 0 && output_rows[o] <= output_rows[o - 1])) return -1;
    engine->forward({tokens, ids, positions, sequence, tables, table_width, outputs, output_rows, params, sampled, logprobs, logits});
    return 0;
}
