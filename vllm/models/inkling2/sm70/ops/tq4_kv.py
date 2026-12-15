# SPDX-License-Identifier: Apache-2.0
"""SM70 TurboQuant-inspired TQ4-NC (H_128 + 16-level Lloyd-Max + baked FP16 NC) for Inkling-2 Global KV.

Layout (128 bytes per token per KV head, head_size=64, dtype=uint8):
  Packed KV [num_blocks, block_size, Hkv, 128] uint8:
    Bytes [0..63]   : K packed 4-bit sign-magnitude Lloyd-Max (128 nibbles, linear nibble order)
    Bytes [64..127] : V packed 4-bit sign-magnitude Lloyd-Max (128 nibbles, linear nibble order)
  Sidecar FP16 norms [num_blocks, block_size, Hkv, 2] float16:
    [..., 0]: K_norm (s_nc_k = ||k||_2 / ||c_k||_2 in real arithmetic, stored as FP16)
    [..., 1]: V_norm (s_nc_v = ||v||_2 / ||c_v||_2 in real arithmetic, stored as FP16)

Encoder scaling:
  For each D=128 vector x, the writer computes u = x / ||x||_2 and applies UNNORMALIZED
  H_128 (so y = H_128 u = sqrt(128) * (H_128 / sqrt(128)) u has unit coordinate variance
  E[y_i^2] = 1), matching the unit-variance N(0,1) Lloyd-Max thresholds and centroids.

Only Inkling-2's 8 global FullAttention visits use TQ4-NC; all 20 SWA layers, 24 conv_state
groups, and DSpark draft KV stay in FP16.
"""

from __future__ import annotations

import os
import weakref
from functools import lru_cache

import torch

TQ4_KV_HEAD_SIZE = 64  # 2 * 64 = 128 bytes per KV head (exact power-of-2, 32 KiB/64-tok block)
TQ4_KV_BYTES_PER_HEAD = 128

# Single canonical source of truth for symmetric 16-level N(0,1) Lloyd-Max codebook.
# All writer & reader FP32/FP16 tables are generated from these exact tuples.
CANONICAL_LM_THRESHOLDS_F32: tuple[float, ...] = (
    0.258283, 0.522509, 0.799664, 1.099353, 1.437070, 1.843164, 2.399685,
)
CANONICAL_LM_CENTROIDS_RAW_F32: tuple[float, ...] = (
    0.128428, 0.388138, 0.656880, 0.942448, 1.256258, 1.617882, 2.068447, 2.730922,
)
_CANONICAL_F16_TENSOR = torch.tensor(CANONICAL_LM_CENTROIDS_RAW_F32, dtype=torch.float16)
CANONICAL_LM_CENTROIDS_F16_BITS: tuple[int, ...] = tuple(
    int(v) for v in _CANONICAL_F16_TENSOR.view(torch.uint16).tolist()
)
CANONICAL_LM_CENTROIDS_F32: tuple[float, ...] = tuple(
    float(v) for v in _CANONICAL_F16_TENSOR.float().tolist()
)

_C_F32_LIST = ", ".join(f"{v:.9g}f" for v in CANONICAL_LM_CENTROIDS_F32)
_C_F16_HEX_LIST = ", ".join(f"0x{b:04x}u" for b in CANONICAL_LM_CENTROIDS_F16_BITS)
_T_F32_LIST = ", ".join(f"{v:.9g}f" for v in CANONICAL_LM_THRESHOLDS_F32)

CUDA_TQ4_H128_HELPERS = (
    r"""
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr float kTq4InvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)

// Canonical FP16-exact symmetric 16-level N(0,1) Lloyd-Max positive centroids
__device__ __forceinline__ float tq4_lm_c_f32(int mag) {
  static constexpr float kC[8] = {__C_F32_LIST__};
  return kC[mag];
}

__device__ __forceinline__ uint16_t tq4_lm_c_f16bits(int mag) {
  static constexpr uint16_t kH[8] = {__C_F16_HEX_LIST__};
  return kH[mag];
}

// Symmetric 128-point Walsh-Hadamard transform across 1 warp (32 lanes x 4 floats).
// H_128^T = H_128, H_128^2 = 128 * I_128.
__device__ __forceinline__ void hadamard128_float4_warp(float4& v, int lane) {
  // Stage 1 (stride 1)
  {
    const float a0 = v.x + v.y, a1 = v.x - v.y;
    const float a2 = v.z + v.w, a3 = v.z - v.w;
    // Stage 2 (stride 2)
    v.x = a0 + a2;
    v.y = a1 + a3;
    v.z = a0 - a2;
    v.w = a1 - a3;
  }
  // Stages 3..7 (strides 4, 8, 16, 32, 64)
#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const float ox = __shfl_xor_sync(0xffffffffu, v.x, mask);
    const float oy = __shfl_xor_sync(0xffffffffu, v.y, mask);
    const float oz = __shfl_xor_sync(0xffffffffu, v.z, mask);
    const float ow = __shfl_xor_sync(0xffffffffu, v.w, mask);
    const float sgn = (lane & mask) ? -1.0f : 1.0f;
    v.x = fmaf(sgn, v.x, ox);
    v.y = fmaf(sgn, v.y, oy);
    v.z = fmaf(sgn, v.z, oz);
    v.w = fmaf(sgn, v.w, ow);
  }
}

__device__ __forceinline__ void hadamard128_float4_div_sqrt128_warp(float4& v, int lane) {
  hadamard128_float4_warp(v, lane);
  v.x *= kTq4InvSqrt128;
  v.y *= kTq4InvSqrt128;
  v.z *= kTq4InvSqrt128;
  v.w *= kTq4InvSqrt128;
}

// 1-instruction warp-register LUT (zero constant-cache bank conflicts on SM70!)
__device__ __forceinline__ float tq4_init_lut_f32(int lane) {
  static constexpr float kC[8] = {__C_F32_LIST__};
  return kC[lane & 7];
}

__device__ __forceinline__ float4 decode_tq4x4_f32_shfl(uint16_t pk, float lut_f32) {
  auto dec1 = [lut_f32](uint32_t nib) -> float {
    const float c = __shfl_sync(0xffffffffu, lut_f32, nib & 7u);
    return __int_as_float(__float_as_int(c) | ((nib & 8u) << 28));
  };
  return make_float4(dec1(pk & 0xFu), dec1((pk >> 4) & 0xFu),
                     dec1((pk >> 8) & 0xFu), dec1((pk >> 12) & 0xFu));
}

__device__ __forceinline__ uint32_t tq4_init_lut_f16bits(int lane) {
  static constexpr uint32_t kC[8] = {__C_F16_HEX_LIST__};
  return kC[lane & 7];
}

// Convergent warp-register shuffle decode of 8 nibbles -> 8 scaled FP16 (uint4).
// All 32 lanes in the warp MUST execute this function together.
__device__ __forceinline__ uint4 decode_tq4x8_scaled_u4_shfl(
    uint32_t pk, uint32_t lut_f16, __half2 s_nc) {
  auto dec2 = [lut_f16, s_nc](uint32_t byte_pair) -> uint32_t {
    const uint32_t n0 = byte_pair & 0xFu;
    const uint32_t n1 = (byte_pair >> 4) & 0xFu;
    const uint32_t h0 = __shfl_sync(0xffffffffu, lut_f16, n0 & 7u) | ((n0 & 8u) << 12);
    const uint32_t h1 = __shfl_sync(0xffffffffu, lut_f16, n1 & 7u) | ((n1 & 8u) << 12);
    union { uint32_t u; __half2 h2; } v, out;
    v.u = h0 | (h1 << 16);
    out.h2 = __hmul2(v.h2, s_nc);
    return out.u;
  };
  return make_uint4(dec2(pk & 0xFFu), dec2((pk >> 8) & 0xFFu),
                    dec2((pk >> 16) & 0xFFu), dec2((pk >> 24) & 0xFFu));
}

// Decode 4 linear nibbles (uint16_t) into 4 unit-scale FP32 values (no s_nc multiply).
__device__ __forceinline__ float4 decode_tq4x4_f32_unscaled(uint16_t pk) {
  auto dec1 = [](uint32_t nib) -> float {
    const float c = tq4_lm_c_f32(nib & 7u);
    return (nib & 8u) ? -c : c;
  };
  return make_float4(dec1(pk & 0xFu), dec1((pk >> 4) & 0xFu),
                     dec1((pk >> 8) & 0xFu), dec1((pk >> 12) & 0xFu));
}

// Decode 8 linear nibbles (uint32_t) into 8 scaled FP16 values packed as uint4.
__device__ __forceinline__ uint4 decode_tq4x8_scaled_u4(uint32_t pk, __half2 s_nc) {
  auto dec2 = [s_nc](uint32_t byte_pair) -> uint32_t {
    const uint32_t n0 = byte_pair & 0xFu;
    const uint32_t n1 = (byte_pair >> 4) & 0xFu;
    const uint16_t h0 = tq4_lm_c_f16bits(n0 & 7u) | ((n0 & 8u) << 12);
    const uint16_t h1 = tq4_lm_c_f16bits(n1 & 7u) | ((n1 & 8u) << 12);
    union { uint32_t u; __half2 h2; } v, out;
    v.u = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
    out.h2 = __hmul2(v.h2, s_nc);
    return out.u;
  };
  return make_uint4(dec2(pk & 0xFFu), dec2((pk >> 8) & 0xFFu),
                    dec2((pk >> 16) & 0xFFu), dec2((pk >> 24) & 0xFFu));
}
"""
    .replace("__C_F32_LIST__", _C_F32_LIST)
    .replace("__C_F16_HEX_LIST__", _C_F16_HEX_LIST)
)

_WRITER_SRC = (
    r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
"""
    + CUDA_TQ4_H128_HELPERS
    + r"""
__device__ __forceinline__ uint16_t pack_fp32x4_to_tq4(float4 y, float& sum_c2) {
  static constexpr float kT[7] = {__T_F32_LIST__};
  static constexpr float kC[8] = {__C_F32_LIST__};
  float arr[4] = {y.x, y.y, y.z, y.w};
  uint32_t pk = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = arr[i];
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t mag = 0u;
    mag += (a >= kT[0]);
    mag += (a >= kT[1]);
    mag += (a >= kT[2]);
    mag += (a >= kT[3]);
    mag += (a >= kT[4]);
    mag += (a >= kT[5]);
    mag += (a >= kT[6]);
    const float c = kC[mag];
    sum_c2 = fmaf(c, c, sum_c2);
    pk |= ((sgn | mag) << (i * 4));
  }
  return static_cast<uint16_t>(pk);
}

// 4 warps/CTA, each warp quantizes 1 (token, kv_head) pair (both K and V).
__global__ void quantize_inkling_tq4_kernel(
    const __half* __restrict__ k_src,
    const __half* __restrict__ v_src,
    uint8_t* __restrict__ kv_dst,
    __half* __restrict__ norm_dst_base,
    const int64_t* __restrict__ slot_i64,
    const int32_t* __restrict__ slot_i32,
    int64_t ks0, int64_t ks1,
    int64_t vs0, int64_t vs1,
    int64_t dst_blk_stride, int64_t dst_slot_stride, int64_t dst_h_stride,
    int64_t n_blk_stride, int64_t n_slot_stride, int64_t n_h_stride,
    int num_tokens, int num_kv_heads, int block_size) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int total = num_tokens * num_kv_heads;
  if (warp_id >= total) return;
  const int tok = warp_id / num_kv_heads;
  const int h = warp_id % num_kv_heads;
  const int64_t slot = slot_i64 ? slot_i64[tok] : static_cast<int64_t>(slot_i32[tok]);
  if (slot < 0) return;

  const int64_t blk = slot / block_size;
  const int64_t off_in_blk = slot - blk * block_size;
  uint8_t* dst = kv_dst + blk * dst_blk_stride + off_in_blk * dst_slot_stride + h * dst_h_stride;
  __half* ndst = norm_dst_base + blk * n_blk_stride + off_in_blk * n_slot_stride + h * n_h_stride;

  auto quant_one = [&](const __half* src_vec, uint8_t* data_dst, __half* norm_dst) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src_vec + lane * 4);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float4 x = make_float4(f0.x, f0.y, f1.x, f1.y);
    float n2 = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, m);
    const float norm_x = sqrtf(n2);
    if (norm_x < 1.0e-8f) {
      reinterpret_cast<uint16_t*>(data_dst)[lane] = 0u;
      if (lane == 0) norm_dst[0] = __float2half_rn(0.0f);
      return;
    }
    const float inv_n = __fdividef(1.0f, norm_x);
    x.x *= inv_n; x.y *= inv_n; x.z *= inv_n; x.w *= inv_n;
    hadamard128_float4_warp(x, lane);
    float sum_c2 = 0.0f;
    const uint16_t pk = pack_fp32x4_to_tq4(x, sum_c2);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sum_c2 += __shfl_xor_sync(0xffffffffu, sum_c2, m);
    reinterpret_cast<uint16_t*>(data_dst)[lane] = pk;
    if (lane == 0) {
      norm_dst[0] = __float2half_rn(norm_x * rsqrtf(fmaxf(sum_c2, 1.0e-12f)));
    }
  };

  quant_one(k_src + (int64_t)tok * ks0 + (int64_t)h * ks1, dst, ndst);
  quant_one(v_src + (int64_t)tok * vs0 + (int64_t)h * vs1, dst + 64, ndst + 1);
}

__global__ void hadamard128_fp16_rows_div_sqrt128_kernel(
    __half* __restrict__ x, int64_t num_rows) {
  const int64_t row = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= num_rows) return;
  __half* p = x + row * 128 + lane * 4;
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  float4 v = make_float4(f0.x, f0.y, f1.x, f1.y);
  hadamard128_float4_div_sqrt128_warp(v, lane);
  const __half2 h0 = __floats2half2_rn(v.x, v.y);
  const __half2 h1 = __floats2half2_rn(v.z, v.w);
  *reinterpret_cast<uint2*>(p) = make_uint2(
      *reinterpret_cast<const uint32_t*>(&h0),
      *reinterpret_cast<const uint32_t*>(&h1));
}

void quantize_inkling_tq4_cuda(
    torch::Tensor k_src, torch::Tensor v_src,
    torch::Tensor kv_dst, torch::Tensor kv_norms, torch::Tensor slot_mapping) {
  const c10::cuda::CUDAGuard guard(k_src.device());
  const int num_tokens = static_cast<int>(slot_mapping.size(0));
  if (num_tokens <= 0) return;
  TORCH_CHECK(k_src.is_cuda() && v_src.is_cuda() && kv_dst.is_cuda() &&
              kv_norms.is_cuda() && slot_mapping.is_cuda(),
              "quantize_inkling_tq4 requires CUDA tensors");
  TORCH_CHECK(k_src.scalar_type() == at::kHalf && v_src.scalar_type() == at::kHalf &&
              k_src.dim() == 3 && v_src.dim() == 3 && k_src.sizes() == v_src.sizes() &&
              k_src.size(0) >= num_tokens && k_src.size(2) == 128 &&
              k_src.stride(2) == 1 && v_src.stride(2) == 1,
              "quantize_inkling_tq4 requires FP16 K/V [>=T, Hkv, 128] contiguous in head dim");
  TORCH_CHECK(kv_dst.scalar_type() == at::kByte && kv_dst.dim() == 4 &&
              kv_dst.size(2) == k_src.size(1) && kv_dst.size(3) == 128 &&
              kv_dst.stride(3) == 1 && (kv_dst.stride(2) % 16) == 0 &&
              (kv_dst.stride(1) % 16) == 0 && (kv_dst.stride(0) % 16) == 0 &&
              reinterpret_cast<uintptr_t>(kv_dst.data_ptr()) % 16 == 0,
              "quantize_inkling_tq4 requires 16B-aligned uint8 kv_dst [N, BS, Hkv, 128]");
  TORCH_CHECK(kv_norms.scalar_type() == at::kHalf && kv_norms.dim() == 4 &&
              kv_norms.size(0) == kv_dst.size(0) && kv_norms.size(1) == kv_dst.size(1) &&
              kv_norms.size(2) == kv_dst.size(2) && kv_norms.size(3) == 2 &&
              kv_norms.stride(3) == 1,
              "quantize_inkling_tq4 requires FP16 kv_norms [N, BS, Hkv, 2]");
  TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.is_contiguous() &&
              (slot_mapping.scalar_type() == at::kLong || slot_mapping.scalar_type() == at::kInt),
              "quantize_inkling_tq4 requires 1D contiguous int32/int64 slot_mapping");
  const int num_kv_heads = static_cast<int>(k_src.size(1));
  const int total = num_tokens * num_kv_heads;
  const int grid = (total + 3) / 4;
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool is_i64 = (slot_mapping.scalar_type() == at::kLong);
  quantize_inkling_tq4_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const __half*>(k_src.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(v_src.data_ptr<at::Half>()),
      kv_dst.data_ptr<uint8_t>(),
      reinterpret_cast<__half*>(kv_norms.data_ptr<at::Half>()),
      is_i64 ? slot_mapping.data_ptr<int64_t>() : nullptr,
      is_i64 ? nullptr : slot_mapping.data_ptr<int32_t>(),
      k_src.stride(0), k_src.stride(1), v_src.stride(0), v_src.stride(1),
      kv_dst.stride(0), kv_dst.stride(1), kv_dst.stride(2),
      kv_norms.stride(0), kv_norms.stride(1), kv_norms.stride(2),
      num_tokens, num_kv_heads, static_cast<int>(kv_dst.size(1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void hadamard128_fp16_rows_div_sqrt128_cuda(torch::Tensor x) {
  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() &&
              x.size(-1) == 128,
              "hadamard128_fp16_rows_div_sqrt128 requires contiguous CUDA FP16 [..., 128]");
  const int64_t num_rows = x.numel() / 128;
  if (num_rows <= 0) return;
  const int grid = static_cast<int>((num_rows + 3) / 4);
  hadamard128_fp16_rows_div_sqrt128_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<__half*>(x.data_ptr<at::Half>()), num_rows);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_inkling_tq4", &quantize_inkling_tq4_cuda);
  m.def("hadamard128_fp16_rows_div_sqrt128", &hadamard128_fp16_rows_div_sqrt128_cuda);
}
"""
    .replace("__C_F32_LIST__", _C_F32_LIST)
    .replace("__T_F32_LIST__", _T_F32_LIST)
)


@lru_cache(maxsize=1)
def _tq4_ext():
    from torch.utils.cpp_extension import load_inline

    ext_dir = os.environ.get(
        "VLLM_INKLING2_SM70_EXT_DIR", "/home/arc/.cache/vllm/inkling2_sm70_tq4_ext"
    )
    os.makedirs(ext_dir, exist_ok=True)
    return load_inline(
        name="inkling2_sm70_tq4_kv_v3",
        cpp_sources="",
        cuda_sources=_WRITER_SRC,
        extra_cuda_cflags=["-O3", "--use_fast_math", "-arch=sm_70"],
        build_directory=ext_dir,
        verbose=False,
    )


# Generation-tracked FP16 norm sidecar [num_blocks, block_size, Hkv, 2] per live KV tensor.
# Keyed by (id(kv_cache), data_ptr, shape, device) with weakref.finalize cleanup so
# freed/reallocated KV tensors can never alias stale norms or leak sidecar VRAM.
_NORMS: dict[tuple, tuple[int, torch.Tensor]] = {}
_NORMS_FINALIZERS: dict[tuple, weakref.finalize] = {}
_NORMS_GEN_COUNTER: int = 0


def _norms_key(kv_cache: torch.Tensor) -> tuple:
    storage = kv_cache.untyped_storage()
    return (int(storage.data_ptr()), int(kv_cache.data_ptr()), tuple(kv_cache.shape), kv_cache.device)


def _evict_norms_key(key: tuple) -> None:
    _NORMS.pop(key, None)
    _NORMS_FINALIZERS.pop(key, None)


def get_tq4_norms(kv_cache: torch.Tensor) -> torch.Tensor:
    global _NORMS_GEN_COUNTER
    key = _norms_key(kv_cache)
    entry = _NORMS.get(key)
    if entry is None:
        _NORMS_GEN_COUNTER += 1
        buf = torch.zeros(
            (kv_cache.shape[0], kv_cache.shape[1], kv_cache.shape[2], 2),
            dtype=torch.float16,
            device=kv_cache.device,
        )
        _NORMS[key] = (_NORMS_GEN_COUNTER, buf)
        _NORMS_FINALIZERS[key] = weakref.finalize(kv_cache.untyped_storage(), _evict_norms_key, key)
        return buf
    return entry[1]


def get_tq4_norms_generation(kv_cache: torch.Tensor) -> int:
    key = _norms_key(kv_cache)
    if key not in _NORMS:
        get_tq4_norms(kv_cache)
    return _NORMS[key][0]


def release_tq4_norms(kv_cache: torch.Tensor) -> None:
    key = _norms_key(kv_cache)
    fin = _NORMS_FINALIZERS.pop(key, None)
    if fin is not None:
        fin.detach()
    _NORMS.pop(key, None)


def is_tq4_kv_cache(kv_cache: torch.Tensor) -> bool:
    return (
        kv_cache.dtype == torch.uint8
        and kv_cache.ndim == 4
        and kv_cache.shape[3] == TQ4_KV_BYTES_PER_HEAD
    )


def quantize_inkling_tq4(
    k_src: torch.Tensor,
    v_src: torch.Tensor,
    kv_dst: torch.Tensor,
    slot_mapping: torch.Tensor,
    kv_norms: torch.Tensor | None = None,
) -> None:
    if kv_norms is None:
        kv_norms = get_tq4_norms(kv_dst)
    _tq4_ext().quantize_inkling_tq4(k_src, v_src, kv_dst, kv_norms, slot_mapping)


def hadamard128_fp16_rows_div_sqrt128_(x: torch.Tensor) -> None:
    _tq4_ext().hadamard128_fp16_rows_div_sqrt128(x)


# Graph-safe scratch buffers for kv_conv_prologue -> quantize_inkling_tq4
_SCRATCH: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def get_tq4_prologue_scratch(
    device: torch.device, num_kv_heads: int, max_tokens: int = 2048
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, num_kv_heads)
    buf = _SCRATCH.get(key)
    if buf is None or buf[0].shape[1] < max_tokens:
        cap = max(max_tokens, 2048)
        k_tmp = torch.empty((1, cap, num_kv_heads, 128), dtype=torch.float16, device=device)
        v_tmp = torch.empty((1, cap, num_kv_heads, 128), dtype=torch.float16, device=device)
        idx = torch.arange(cap, dtype=torch.int64, device=device)
        buf = (k_tmp, v_tmp, idx)
        _SCRATCH[key] = buf
    return buf
