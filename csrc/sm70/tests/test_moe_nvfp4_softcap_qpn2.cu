// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Wave 5 parity test for:
//   1. Inkling-2 QPN2_VEC4 HMMA.884 Softcapped SwiGLU MoE
//      (onecat_moe_nvfp4_qpn_prepack + onecat_moe_nvfp4_grouped_forward)
//      across M in {1, 2, 4, 8, 64, 600} at H=2304, I=576, E=16, top_k=8.
//      across M in {1, 2, 4, 8}.
//   3. Direct FP64 host check verifying sigmoid(g) uses uncapped g.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

static constexpr double kE2M1Host[16] = {
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline double fp8_e4m3_host_to_f64(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t m = static_cast<uint32_t>(b) & 0x07u;
  double val = 0.0;
  if (e == 0u) {
    val = std::ldexp(static_cast<double>(m), -9);
  } else if (e == 0x0Fu && m == 0x07u) {
    return 0.0;
  } else {
    val = std::ldexp(1.0 + static_cast<double>(m) / 8.0, static_cast<int>(e) - 7);
  }
  return s ? -val : val;
}

inline uint8_t make_fp8_e4m3_safe(uint64_t r) {
  // Normal exponents 4..9 (~0.125..4.0) avoid FP16 overflow while covering wide range.
  const uint32_t exp = static_cast<uint32_t>(4u + (r % 5u));
  const uint32_t mant = static_cast<uint32_t>((r >> 8) & 7u);
  return static_cast<uint8_t>((exp << 3) | mant);
}

struct XorShift64 {
  uint64_t s;
  explicit XorShift64(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
  }
  float next_f32(float scale) {
    const double u = static_cast<double>(next() & 0xFFFFFFu) / 8388608.0 - 1.0;
    return static_cast<float>(u * scale);
  }
};

struct Parity {
  double cos_sim = 0.0;
  double max_abs = 0.0;
  double rms_err = 0.0;
  double ref_rms = 0.0;
  int nonfinite = 0;
};

Parity compare_fp16(const std::vector<half>& ref, const std::vector<half>& got) {
  Parity p{};
  double dot = 0.0, na = 0.0, nb = 0.0, se = 0.0;
  const size_t n = ref.size();
  for (size_t i = 0; i < n; ++i) {
    const double a = static_cast<double>(__half2float(ref[i]));
    const double b = static_cast<double>(__half2float(got[i]));
    if (!std::isfinite(a) || !std::isfinite(b)) {
      ++p.nonfinite;
      continue;
    }
    const double d = std::fabs(a - b);
    if (d > p.max_abs) p.max_abs = d;
    dot += a * b;
    na += a * a;
    nb += b * b;
    se += (a - b) * (a - b);
  }
  p.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
  p.rms_err = std::sqrt(se / static_cast<double>(n));
  p.ref_rms = std::sqrt(na / static_cast<double>(n));
  return p;
}

bool run_suite(OnecatSession sess, OnecatStream stream) {
  constexpr int32_t H = 2304;
  constexpr int32_t I = 576;
  constexpr int32_t E = 16;
  constexpr int32_t TK = 8;
  constexpr float kGateCap = 4.0f;
  constexpr float kUpCap = 25.0f;
  constexpr float kW13Gs = 0.0625f;
  constexpr float kW2Gs = 0.0625f;

  XorShift64 rng(0x5A17F00D20261230ull);
  const size_t w13_c_bytes = static_cast<size_t>(E) * (2 * I) * (H / 2);
  const size_t w13_s_bytes = static_cast<size_t>(E) * (2 * I) * (H / 16);
  const size_t w2_c_bytes = static_cast<size_t>(E) * H * (I / 2);
  const size_t w2_s_bytes = static_cast<size_t>(E) * H * (I / 16);

  std::vector<uint8_t> h_w13_c(w13_c_bytes);
  std::vector<uint8_t> h_w13_s(w13_s_bytes);
  std::vector<uint8_t> h_w2_c(w2_c_bytes);
  std::vector<uint8_t> h_w2_s(w2_s_bytes);
  for (auto& b : h_w13_c) b = static_cast<uint8_t>(rng.next() & 0xFFu);
  for (auto& b : h_w13_s) b = make_fp8_e4m3_safe(rng.next());
  for (auto& b : h_w2_c) b = static_cast<uint8_t>(rng.next() & 0xFFu);
  for (auto& b : h_w2_s) b = make_fp8_e4m3_safe(rng.next());

  // Per-expert global scales slightly varied around kW13Gs/kW2Gs.
  std::vector<float> h_w13_gs(E), h_w2_gs(E);
  for (int e = 0; e < E; ++e) {
    h_w13_gs[e] = kW13Gs * (0.75f + 0.05f * static_cast<float>(e & 7));
    h_w2_gs[e] = kW2Gs * (0.80f + 0.04f * static_cast<float>(e & 7));
  }

  void *d_w13_c = nullptr, *d_w13_s = nullptr;
  void *d_w2_c = nullptr, *d_w2_s = nullptr;
  void *d_w13_qc_v4 = nullptr, *d_w13_qs_v4 = nullptr;
  void *d_w2_qc_v4 = nullptr, *d_w2_qs_v4 = nullptr;
  void *d_w13_qc_q2 = nullptr, *d_w13_qs_q2 = nullptr;
  void *d_w2_qc_q2 = nullptr, *d_w2_qs_q2 = nullptr;
  void *d_w13_gs = nullptr, *d_w2_gs = nullptr;

  CHECK_OK(onecat_vram_alloc(sess, w13_c_bytes, &d_w13_c));
  CHECK_OK(onecat_vram_alloc(sess, w13_s_bytes, &d_w13_s));
  CHECK_OK(onecat_vram_alloc(sess, w2_c_bytes, &d_w2_c));
  CHECK_OK(onecat_vram_alloc(sess, w2_s_bytes, &d_w2_s));
  CHECK_OK(onecat_vram_alloc(sess, w13_c_bytes, &d_w13_qc_v4));
  CHECK_OK(onecat_vram_alloc(sess, w13_s_bytes, &d_w13_qs_v4));
  CHECK_OK(onecat_vram_alloc(sess, w2_c_bytes, &d_w2_qc_v4));
  CHECK_OK(onecat_vram_alloc(sess, w2_s_bytes, &d_w2_qs_v4));
  CHECK_OK(onecat_vram_alloc(sess, w13_c_bytes, &d_w13_qc_q2));
  CHECK_OK(onecat_vram_alloc(sess, w13_s_bytes, &d_w13_qs_q2));
  CHECK_OK(onecat_vram_alloc(sess, w2_c_bytes, &d_w2_qc_q2));
  CHECK_OK(onecat_vram_alloc(sess, w2_s_bytes, &d_w2_qs_q2));
  CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(E) * sizeof(float), &d_w13_gs));
  CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(E) * sizeof(float), &d_w2_gs));

  CHECK_OK(onecat_memcpy_h2d_async(d_w13_c, h_w13_c.data(), w13_c_bytes, stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_w13_s, h_w13_s.data(), w13_s_bytes, stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_w2_c, h_w2_c.data(), w2_c_bytes, stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_w2_s, h_w2_s.data(), w2_s_bytes, stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_w13_gs, h_w13_gs.data(), E * sizeof(float), stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_w2_gs, h_w2_gs.data(), E * sizeof(float), stream));

  // Prepack VEC4 interleaved (W13 + W2)
  {
    OnecatMoeNvfp4PrepackDesc p{};
    p.raw_codes = d_w13_c;
    p.raw_scales = d_w13_s;
    p.dst_qcodes = d_w13_qc_v4;
    p.dst_qscales = d_w13_qs_v4;
    p.num_experts = E;
    p.n_rows = 2 * I;
    p.k_cols = H;
    p.vec4_interleaved = true;
    p.is_w13 = true;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p, stream));

    p.raw_codes = d_w2_c;
    p.raw_scales = d_w2_s;
    p.dst_qcodes = d_w2_qc_v4;
    p.dst_qscales = d_w2_qs_v4;
    p.n_rows = H;
    p.k_cols = I;
    p.is_w13 = false;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p, stream));
  }

  // Prepack non-VEC4 QPN2 (W13 + W2)
  {
    OnecatMoeNvfp4PrepackDesc p{};
    p.raw_codes = d_w13_c;
    p.raw_scales = d_w13_s;
    p.dst_qcodes = d_w13_qc_q2;
    p.dst_qscales = d_w13_qs_q2;
    p.num_experts = E;
    p.n_rows = 2 * I;
    p.k_cols = H;
    p.vec4_interleaved = false;
    p.is_w13 = false;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p, stream));

    p.raw_codes = d_w2_c;
    p.raw_scales = d_w2_s;
    p.dst_qcodes = d_w2_qc_q2;
    p.dst_qscales = d_w2_qs_q2;
    p.n_rows = H;
    p.k_cols = I;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p, stream));
  }

  constexpr int32_t kMaxM = 600;
  constexpr size_t kWsBytes = 128ull * 1024ull * 1024ull;
  void *d_x = nullptr, *d_ids = nullptr, *d_wts = nullptr;
  void *d_ref = nullptr, *d_got = nullptr, *d_ws = nullptr;
  CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(kMaxM) * H * sizeof(half), &d_x));
  CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(kMaxM) * TK * sizeof(int32_t), &d_ids));
  CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(kMaxM) * TK * sizeof(float), &d_wts));
  CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(kMaxM) * H * sizeof(half), &d_ref));
  CHECK_OK(onecat_vram_alloc(sess, static_cast<size_t>(kMaxM) * H * sizeof(half), &d_got));
  CHECK_OK(onecat_vram_alloc(sess, kWsBytes, &d_ws));

  // Generate inputs large enough to exercise gate softcap (gate > 4.0) & uncapped sigmoid!
  std::vector<half> h_x(static_cast<size_t>(kMaxM) * H);
  for (auto& v : h_x) v = __float2half_rn(rng.next_f32(0.8f));
  std::vector<int32_t> h_ids(static_cast<size_t>(kMaxM) * TK);
  std::vector<float> h_wts(static_cast<size_t>(kMaxM) * TK);
  for (int m = 0; m < kMaxM; ++m) {
    // Pick TK distinct experts deterministically.
    int chosen[TK];
    float sum = 0.0f;
    for (int k = 0; k < TK; ++k) {
      int e;
      for (;;) {
        e = static_cast<int>(rng.next() % E);
        bool dup = false;
        for (int j = 0; j < k; ++j) {
          if (chosen[j] == e) dup = true;
        }
        if (!dup) break;
      }
      chosen[k] = e;
      h_ids[static_cast<size_t>(m) * TK + k] = e;
      const float w = 0.1f + 0.9f * (static_cast<float>(rng.next() & 0xFFFFu) / 65535.0f);
      h_wts[static_cast<size_t>(m) * TK + k] = w;
      sum += w;
    }
    for (int k = 0; k < TK; ++k) {
      h_wts[static_cast<size_t>(m) * TK + k] /= sum;
    }
  }
  CHECK_OK(onecat_memcpy_h2d_async(d_x, h_x.data(), h_x.size() * sizeof(half), stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), stream));
  CHECK_OK(onecat_memcpy_h2d_async(d_wts, h_wts.data(), h_wts.size() * sizeof(float), stream));
  CHECK_OK(onecat_stream_sync(stream));

  // Direct FP64 host check on M=1 confirms exact softcap formula (uncapped g in sigmoid(g))
  // against onecat_moe_nvfp4_softcap_forward(RAW).
  {
    OnecatMoeNvfp4SoftcapDesc sc{};
    sc.hidden_states = d_x;
    sc.w13_codes = d_w13_c;
    sc.w13_scales = d_w13_s;
    sc.w13_gscales = static_cast<const float*>(d_w13_gs);
    sc.w13_global_scale_host = kW13Gs;
    sc.w2_codes = d_w2_c;
    sc.w2_scales = d_w2_s;
    sc.w2_gscales = static_cast<const float*>(d_w2_gs);
    sc.w2_global_scale_host = kW2Gs;
    sc.expert_ids = static_cast<const int32_t*>(d_ids);
    sc.expert_weights = static_cast<const float*>(d_wts);
    sc.output = d_ref;
    sc.workspace = d_ws;
    sc.workspace_bytes = kWsBytes;
    sc.num_tokens = 1;
    sc.num_experts = E;
    sc.top_k = TK;
    sc.hidden_size = H;
    sc.intermediate_size = I;
    sc.gate_softcap = kGateCap;
    sc.up_softcap = kUpCap;
    sc.layout = ONECAT_LAYOUT_NVFP4_RAW;
    CHECK_OK(onecat_moe_nvfp4_softcap_forward(sess, &sc, stream));
    std::vector<half> h_raw(H);
    CHECK_OK(onecat_memcpy_d2h_async(h_raw.data(), d_ref, H * sizeof(half), stream));
    CHECK_OK(onecat_stream_sync(stream));

    std::vector<double> inter(static_cast<size_t>(TK) * I, 0.0);
    for (int k = 0; k < TK; ++k) {
      const int e = h_ids[k];
      const double gs = static_cast<double>(h_w13_gs[e]);
      for (int c = 0; c < I; ++c) {
        double dg = 0.0, du = 0.0;
        const size_t gb = (static_cast<size_t>(e) * 2 * I + c) * (H / 16);
        const size_t ub = (static_cast<size_t>(e) * 2 * I + I + c) * (H / 16);
        for (int g = 0; g < H / 16; ++g) {
          const double sg = fp8_e4m3_host_to_f64(h_w13_s[gb + g]);
          const double su = fp8_e4m3_host_to_f64(h_w13_s[ub + g]);
          for (int j = 0; j < 8; ++j) {
            const uint8_t bg = h_w13_c[(gb + g) * 8 + j];
            const uint8_t bu = h_w13_c[(ub + g) * 8 + j];
            const double x0 = static_cast<double>(__half2float(h_x[g * 16 + j * 2]));
            const double x1 = static_cast<double>(__half2float(h_x[g * 16 + j * 2 + 1]));
            dg += (kE2M1Host[bg & 0xF] * sg) * x0 + (kE2M1Host[bg >> 4] * sg) * x1;
            du += (kE2M1Host[bu & 0xF] * su) * x0 + (kE2M1Host[bu >> 4] * su) * x1;
          }
        }
        const double gv = dg * gs;
        const double uv = du * gs;
        const double gf = kGateCap * std::tanh(gv / kGateCap);
        const double uf = kUpCap * std::tanh(uv / kUpCap);
        const double sig = 1.0 / (1.0 + std::exp(-gv));
        inter[static_cast<size_t>(k) * I + c] =
            static_cast<double>(__half2float(__float2half_rn(static_cast<float>(gf * sig * uf))));
      }
    }
    std::vector<half> h_host_ref(H);
    for (int col = 0; col < H; ++col) {
      double tot = 0.0;
      for (int k = 0; k < TK; ++k) {
        const int e = h_ids[k];
        const double ew = static_cast<double>(h_wts[k]);
        const double gs = static_cast<double>(h_w2_gs[e]);
        const size_t wb = (static_cast<size_t>(e) * H + col) * (I / 16);
        double d = 0.0;
        for (int g = 0; g < I / 16; ++g) {
          const double sw = fp8_e4m3_host_to_f64(h_w2_s[wb + g]);
          for (int j = 0; j < 8; ++j) {
            const uint8_t bw = h_w2_c[(wb + g) * 8 + j];
            const double a0 = inter[static_cast<size_t>(k) * I + g * 16 + j * 2];
            const double a1 = inter[static_cast<size_t>(k) * I + g * 16 + j * 2 + 1];
            d += (kE2M1Host[bw & 0xF] * sw) * a0 + (kE2M1Host[bw >> 4] * sw) * a1;
          }
        }
        tot += d * gs * ew;
      }
      h_host_ref[col] = __float2half_rn(static_cast<float>(tot));
    }
    const Parity p = compare_fp16(h_host_ref, h_raw);
    std::printf("[HOST_FP64 vs RAW]   M=  1 cos=%.8f max_abs=%.6f rms_err=%.6f ref_rms=%.4f nonfin=%d\n",
                p.cos_sim, p.max_abs, p.rms_err, p.ref_rms, p.nonfinite);
    CHECK_COND(p.nonfinite == 0 && p.cos_sim > 0.99999, "HOST_FP64 vs RAW M=1 parity");
  }

  // Test 1: QPN2_VEC4 HMMA.884 Softcap MoE vs RAW baseline for M in {1,2,4,8,64,600}
  const int32_t kMs[] = {1, 2, 4, 8, 64, 600};
  for (int32_t M : kMs) {
    OnecatMoeNvfp4SoftcapDesc sc{};
    sc.hidden_states = d_x;
    sc.w13_codes = d_w13_c;
    sc.w13_scales = d_w13_s;
    sc.w13_gscales = static_cast<const float*>(d_w13_gs);
    sc.w13_global_scale_host = kW13Gs;
    sc.w2_codes = d_w2_c;
    sc.w2_scales = d_w2_s;
    sc.w2_gscales = static_cast<const float*>(d_w2_gs);
    sc.w2_global_scale_host = kW2Gs;
    sc.expert_ids = static_cast<const int32_t*>(d_ids);
    sc.expert_weights = static_cast<const float*>(d_wts);
    sc.output = d_ref;
    sc.workspace = d_ws;
    sc.workspace_bytes = kWsBytes;
    sc.num_tokens = M;
    sc.num_experts = E;
    sc.top_k = TK;
    sc.hidden_size = H;
    sc.intermediate_size = I;
    sc.gate_softcap = kGateCap;
    sc.up_softcap = kUpCap;
    sc.layout = ONECAT_LAYOUT_NVFP4_RAW;
    CHECK_OK(onecat_moe_nvfp4_softcap_forward(sess, &sc, stream));

    std::vector<half> h_ref(static_cast<size_t>(M) * H);
    std::vector<half> h_got(static_cast<size_t>(M) * H);
    CHECK_OK(onecat_memcpy_d2h_async(h_ref.data(), d_ref, h_ref.size() * sizeof(half), stream));

    OnecatMoeNvfp4GroupedDesc gd{};
    gd.hidden_states = d_x;
    gd.w13_codes = d_w13_qc_v4;
    gd.w13_scales = d_w13_qs_v4;
    gd.w13_gscales = static_cast<const float*>(d_w13_gs);
    gd.w13_global_scale_host = kW13Gs;
    gd.w2_codes = d_w2_qc_v4;
    gd.w2_scales = d_w2_qs_v4;
    gd.w2_gscales = static_cast<const float*>(d_w2_gs);
    gd.w2_global_scale_host = kW2Gs;
    gd.expert_ids = static_cast<const int32_t*>(d_ids);
    gd.expert_weights = static_cast<const float*>(d_wts);
    gd.output = d_got;
    gd.workspace = d_ws;
    gd.workspace_bytes = kWsBytes;
    gd.num_tokens = M;
    gd.num_experts = E;
    gd.top_k = TK;
    gd.hidden_size = H;
    gd.intermediate_size = I;
    gd.swiglu_limit = 0.0f;
    gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    gd.vec4_interleaved = true;
    gd.activation = ONECAT_MOE_ACT_SOFTCAP_SWIGLU;
    gd.gate_softcap = kGateCap;
    gd.up_softcap = kUpCap;
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
    CHECK_OK(onecat_memcpy_d2h_async(h_got.data(), d_got, h_got.size() * sizeof(half), stream));
    CHECK_OK(onecat_stream_sync(stream));

    const Parity p = compare_fp16(h_ref, h_got);
    std::printf("[QPN2_VEC4 vs RAW]   M=%3d cos=%.8f max_abs=%.6f rms_err=%.6f ref_rms=%.4f nonfin=%d\n",
                M, p.cos_sim, p.max_abs, p.rms_err, p.ref_rms, p.nonfinite);
    CHECK_COND(p.nonfinite == 0 && p.cos_sim > 0.9999,
               "QPN2_VEC4 SOFTCAP_SWIGLU vs RAW parity failed");

    // Also test non-vec4 QPN2 at M=4 and M=600 (prefill)
    if (M == 4 || M == 600) {
      gd.w13_codes = d_w13_qc_q2;
      gd.w13_scales = d_w13_qs_q2;
      gd.w2_codes = d_w2_qc_q2;
      gd.w2_scales = d_w2_qs_q2;
      gd.vec4_interleaved = false;
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
      CHECK_OK(onecat_memcpy_d2h_async(h_got.data(), d_got, h_got.size() * sizeof(half), stream));
      CHECK_OK(onecat_stream_sync(stream));
      const Parity pq = compare_fp16(h_ref, h_got);
      std::printf("[QPN2_NOV4 vs RAW]   M=%3d cos=%.8f max_abs=%.6f rms_err=%.6f ref_rms=%.4f nonfin=%d\n",
                  M, pq.cos_sim, pq.max_abs, pq.rms_err, pq.ref_rms, pq.nonfinite);
      CHECK_COND(pq.nonfinite == 0 && pq.cos_sim > 0.9999,
                 "QPN2 non-vec4 SOFTCAP_SWIGLU vs RAW parity failed");
    }

    // Test RAW fallback inside grouped_forward at M=4
    if (M == 4) {
      gd.w13_codes = d_w13_c;
      gd.w13_scales = d_w13_s;
      gd.w2_codes = d_w2_c;
      gd.w2_scales = d_w2_s;
      gd.layout = ONECAT_LAYOUT_NVFP4_RAW;
      gd.vec4_interleaved = false;
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
      CHECK_OK(onecat_memcpy_d2h_async(h_got.data(), d_got, h_got.size() * sizeof(half), stream));
      CHECK_OK(onecat_stream_sync(stream));
      const Parity pr = compare_fp16(h_ref, h_got);
      std::printf("[GROUPED_RAW vs RAW] M=%3d cos=%.8f max_abs=%.6f rms_err=%.6f ref_rms=%.4f nonfin=%d\n",
                  M, pr.cos_sim, pr.max_abs, pr.rms_err, pr.ref_rms, pr.nonfinite);
      CHECK_COND(pr.nonfinite == 0 && pr.cos_sim > 0.99999,
                 "grouped_forward RAW SOFTCAP_SWIGLU parity failed");
    }
  }

  onecat_vram_free(sess, d_w13_c);
  onecat_vram_free(sess, d_w13_s);
  onecat_vram_free(sess, d_w2_c);
  onecat_vram_free(sess, d_w2_s);
  onecat_vram_free(sess, d_w13_qc_v4);
  onecat_vram_free(sess, d_w13_qs_v4);
  onecat_vram_free(sess, d_w2_qc_v4);
  onecat_vram_free(sess, d_w2_qs_v4);
  onecat_vram_free(sess, d_w13_qc_q2);
  onecat_vram_free(sess, d_w13_qs_q2);
  onecat_vram_free(sess, d_w2_qc_q2);
  onecat_vram_free(sess, d_w2_qs_q2);
  onecat_vram_free(sess, d_w13_gs);
  onecat_vram_free(sess, d_w2_gs);
  onecat_vram_free(sess, d_x);
  onecat_vram_free(sess, d_ids);
  onecat_vram_free(sess, d_wts);
  onecat_vram_free(sess, d_ref);
  onecat_vram_free(sess, d_got);
  onecat_vram_free(sess, d_ws);
  return true;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA GPUs found (%s)\n", onecat_last_error());
    return 1;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  run_suite(sess, stream);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  if (g_failures == 0) {
    std::printf("\n[PASS] test_moe_nvfp4_softcap_qpn2 (0 failures)\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_moe_nvfp4_softcap_qpn2 (%d failures)\n", g_failures);
  return 1;
}
