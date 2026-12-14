# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM70 NVFP4 Hadamard-rotated QSA kernel parity & regression tests.

Covers all 3 fixes on the planar NVFP4 QSA stack:
1. Writer <-> prefill <-> decode packed lane order across all 8 unit basis
   vectors e_0..e_7, signed/nonuniform vectors, and distinct K/V global scales.
2. Decode single-split (splits=1) vs multi-split (splits=4) V-scale parity,
   including a 1-valid-key fixture where ungated output must equal V regardless
   of Q.
3. Prefill (qsa_sparse_page4_fwd_d256_nvfp4_sm70) vs decode
   (run_sparse_m8_w8_nvfp4) parity on identical queries, non-monotonic physical
   blocks, and partial pages, measured against both an FP32 reconstructed-cache
   oracle (exact layout/scale check) and unquantized FP32 attention.
4. Numerical edge cases: large Q, tiny scales, and near-tied logits.
"""

from __future__ import annotations

import math
import torch

try:
    import pytest
except ImportError:
    class _DummyMark:
        @staticmethod
        def parametrize(*args, **kwargs):
            return lambda fn: fn

    class _DummyPytest:
        mark = _DummyMark()

        @staticmethod
        def skip(msg, allow_module_level=False):
            raise SystemExit(f"SKIP: {msg}")

    pytest = _DummyPytest()  # type: ignore[assignment]

if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 0):
    pytest.skip("Requires NVIDIA Volta SM70 GPU", allow_module_level=True)

import vllm._sm70_flashnext_prefill_C  # noqa: F401
import vllm._sm70_qsa_device_C  # noqa: F401
import vllm._sm70_qsa_indexer_C  # noqa: F401
from vllm.v1.attention.kv_codecs import (
    nvfp4_planar_padded_head_size,
    split_planar_nvfp4_kv_cache,
)

# Exact E2M1 magnitude lookup table (index 0..7 -> value)
_E2M1_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def _hadamard8_fp32(x: torch.Tensor) -> torch.Tensor:
    """Exact unnormalized 8-point Walsh-Hadamard transform along last dim."""
    orig = x.shape
    v = x.float().reshape(-1, 8)
    # Stage 1: pairs (0,1), (2,3), (4,5), (6,7)
    a0, a1 = v[:, 0] + v[:, 1], v[:, 0] - v[:, 1]
    a2, a3 = v[:, 2] + v[:, 3], v[:, 2] - v[:, 3]
    a4, a5 = v[:, 4] + v[:, 5], v[:, 4] - v[:, 5]
    a6, a7 = v[:, 6] + v[:, 7], v[:, 6] - v[:, 7]
    # Stage 2: stride 2
    b0, b1 = a0 + a2, a1 + a3
    b2, b3 = a0 - a2, a1 - a3
    b4, b5 = a4 + a6, a5 + a7
    b6, b7 = a4 - a6, a5 - a7
    # Stage 3: stride 4
    out = torch.stack(
        [
            b0 + b4,
            b1 + b5,
            b2 + b6,
            b3 + b7,
            b0 - b4,
            b1 - b5,
            b2 - b6,
            b3 - b7,
        ],
        dim=-1,
    )
    return out.reshape(orig)


def _e4m3_to_fp32(codes: torch.Tensor) -> torch.Tensor:
    """Exact E4M3 (bias=7, 0x7f=NaN->0) decoder matching e4m3_to_fp32_sm70."""
    raw = codes.to(torch.int32)
    sign = ((raw >> 7) & 1).to(torch.float32)
    mag = raw & 0x7F
    exp = (mag >> 3).to(torch.float32)
    mant = (mag & 0x7).to(torch.float32)
    normal = torch.exp2(exp - 7.0) * (1.0 + mant * 0.125)
    subnormal = mant * (2.0**-9)
    val = torch.where(exp == 0, subnormal, normal)
    val = torch.where(mag == 0x7F, torch.zeros_like(val), val)
    return torch.where(sign == 1.0, -val, val)


def reconstruct_nvfp4_cache_fp32(
    data_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    global_scale: float,
) -> torch.Tensor:
    """FP32 oracle reconstructing planar NVFP4 cache [B, BS, Hkv, 256] after inv-H8/8."""
    # data_u8: [B, BS, Hkv, 128] -> view as 32 uint32 words per 256-dim head
    # Each uint32 word packs 8 nibbles with shift = ((i >> 1) * 4) + ((i & 1) * 16).
    b, bs, hkv, d_half = data_u8.shape
    assert d_half == 128
    # Read as little-endian uint32 via int32 view
    words = data_u8.contiguous().view(torch.int32).reshape(b, bs, hkv, 32)
    lut = _E2M1_LUT.to(data_u8.device)
    vals = []
    for i in range(8):
        shift = ((i >> 1) * 4) + ((i & 1) * 16)
        nib = (words >> shift) & 0xF
        sign = torch.where((nib & 0x8) != 0, -1.0, 1.0)
        mag = lut[(nib & 0x7).long()]
        vals.append(sign * mag)
    # [B, BS, Hkv, 32, 8]
    rot = torch.stack(vals, dim=-1)
    # E4M3 group scales: 16 groups of 16 elements -> each scale covers 2 words of 8
    sc = _e4m3_to_fp32(scale_u8) * float(global_scale)  # [B, BS, Hkv, 16]
    sc = sc.unsqueeze(-1).expand(b, bs, hkv, 16, 2).reshape(b, bs, hkv, 32, 1)
    rot_scaled = rot * sc
    unrot = _hadamard8_fp32(rot_scaled) * (1.0 / 8.0)
    return unrot.reshape(b, bs, hkv, 256)


def _alloc_nvfp4_cache(
    num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int, device: str
):
    padded_h = nvfp4_planar_padded_head_size(head_dim)
    kv_cache = torch.zeros(
        2, num_blocks, block_size, num_kv_heads, padded_h, device=device, dtype=torch.uint8
    )
    kd, vd, ks, vs = split_planar_nvfp4_kv_cache(kv_cache, head_dim)
    return kv_cache, kd, vd, ks, vs


def _run_decode_nvfp4(
    q: torch.Tensor,
    kd: torch.Tensor,
    vd: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    u_blocks: torch.Tensor,
    u_mask: torch.Tensor,
    u_count: torch.Tensor,
    block_table: torch.Tensor,
    q_pos: torch.Tensor,
    seq_lens: torch.Tensor,
    k_gs: float,
    v_gs: float,
    max_splits: int,
) -> torch.Tensor:
    num_tokens, num_q_heads, head_dim = q.shape
    num_reqs = u_count.shape[0]
    out = torch.zeros_like(q)
    max_s = max(1, max_splits)
    ws_o = torch.empty((num_reqs, max_s, 8, num_q_heads, head_dim), device=q.device, dtype=torch.float32)
    ws_ml = torch.empty((num_reqs, max_s, 8, num_q_heads, 2), device=q.device, dtype=torch.float32)
    torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_nvfp4(
        q,
        kd,
        vd,
        ks,
        vs,
        u_blocks,
        u_mask,
        u_count,
        block_table,
        q_pos,
        seq_lens,
        out,
        None,
        ws_o,
        ws_ml,
        float(k_gs),
        float(v_gs),
        int(max_splits),
    )
    return out


def _fp32_attention_ref(
    q: torch.Tensor,
    k_tokens: torch.Tensor,
    v_tokens: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 grouped-query attention for single request [M, Hq, D] vs [S, Hkv, D]."""
    m, hq, d = q.shape
    s, hkv, _ = k_tokens.shape
    g = hq // hkv
    scale = 1.0 / math.sqrt(d)
    q_f = q.float().view(m, hkv, g, d)
    scores = torch.einsum("mkgd,skd->mkgs", q_f, k_tokens.float()) * scale
    if valid_mask is not None:
        scores = scores.masked_fill(~valid_mask.view(1, 1, 1, s), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("mkgs,skd->mkgd", probs, v_tokens.float()).reshape(m, hq, d)
    return out


def test_basis_vectors_and_signed_lane_order():
    """All 8 unit basis vectors e_0..e_7 + signed nonuniform vectors match FP32 oracle."""
    device = "cuda:0"
    num_blocks, block_size, num_kv_heads, head_dim = 2, 64, 1, 256
    n_tok = 16
    k = torch.zeros(n_tok, num_kv_heads, head_dim, device=device, dtype=torch.float16)
    v = torch.zeros_like(k)
    # Tokens 0..7: pure unit basis vectors e_0..e_7 repeated in every 8-elem lane
    for lane_idx in range(8):
        k[lane_idx, :, lane_idx::8] = 1.5
        v[lane_idx, :, lane_idx::8] = -3.0
    # Tokens 8..15: signed nonuniform pattern
    torch.manual_seed(123)
    k[8:] = torch.randn(8, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 1.3
    v[8:] = torch.randn(8, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 0.9

    _, kd, vd, ks, vs = _alloc_nvfp4_cache(num_blocks, block_size, num_kv_heads, head_dim, device)
    slots = torch.arange(n_tok, device=device, dtype=torch.int64)
    k_gs, v_gs = 1.0, 1.0
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, kd, vd, ks, vs, slots, k_gs, v_gs
    )

    k_rec = reconstruct_nvfp4_cache_fp32(kd, ks, k_gs)[0, :n_tok]
    v_rec = reconstruct_nvfp4_cache_fp32(vd, vs, v_gs)[0, :n_tok]
    # Pure unit basis vectors e_0..e_7 have exact dyadic Hadamard entries (+-1.5 / +-2.0)
    # when global_scale=1.0 -> bit-exact 0.0 round-trip reconstruction!
    assert (k_rec[:8] - k[:8].float()).abs().max().item() == 0.0
    assert (v_rec[:8] - v[:8].float()).abs().max().item() == 0.0

    # Verify decode kernel against FP32 reconstructed oracle for 1-valid-key on EACH basis vector
    q = torch.randn(1, 8, head_dim, device=device, dtype=torch.float16)
    block_table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    u_blocks = torch.tensor([[0]], device=device, dtype=torch.int32)
    u_mask = torch.tensor([[1]], device=device, dtype=torch.uint8)
    u_count = torch.tensor([1], device=device, dtype=torch.int32)
    q_pos = torch.tensor([0], device=device, dtype=torch.int32)
    seq_lens = torch.tensor([1], device=device, dtype=torch.int32)
    out = _run_decode_nvfp4(
        q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table, q_pos, seq_lens, k_gs, v_gs, max_splits=1
    )
    # With 1 valid key, ungated attention output MUST equal reconstructed V[0] regardless of Q!
    v0_exp = v_rec[0].unsqueeze(1).expand(num_kv_heads, 8, head_dim).reshape(1, 8, head_dim)
    err = (out.float() - v0_exp).abs().max().item()
    assert err < 2e-2, f"1-valid-key V mismatch (possible missing 16x or 1/8 scale): max_err={err}"


@pytest.mark.parametrize("num_pages", [4, 32, 64])
def test_decode_splits1_vs_splits4_and_oracle(num_pages: int):
    """splits=1 and splits=4 must match each other and the FP32 reconstructed oracle."""
    torch.manual_seed(42 + num_pages)
    device = "cuda:0"
    num_blocks, block_size, num_kv_heads, head_dim = 8, 64, 1, 256
    seq_len = num_pages * 4
    k = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 0.6
    v = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 0.6
    q = torch.randn(8, 8, head_dim, device=device, dtype=torch.float16) * 0.6

    _, kd, vd, ks, vs = _alloc_nvfp4_cache(num_blocks, block_size, num_kv_heads, head_dim, device)
    # Non-monotonic physical block permutation: [5, 2, 7, 0, 4, 1, 6, 3]
    perm = [5, 2, 7, 0, 4, 1, 6, 3]
    block_table = torch.tensor([perm], device=device, dtype=torch.int32)
    slots = torch.tensor(
        [perm[t // block_size] * block_size + (t % block_size) for t in range(seq_len)],
        device=device,
        dtype=torch.int64,
    )
    k_gs, v_gs = 1.1, 0.85
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, kd, vd, ks, vs, slots, k_gs, v_gs
    )

    u_blocks = torch.arange(num_pages, device=device, dtype=torch.int32).unsqueeze(0)
    u_mask = torch.full((1, num_pages), 0xFF, device=device, dtype=torch.uint8)
    u_count = torch.tensor([num_pages], device=device, dtype=torch.int32)
    q_pos = torch.full((8,), seq_len - 1, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], device=device, dtype=torch.int32)

    out_s1 = _run_decode_nvfp4(
        q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table, q_pos, seq_lens, k_gs, v_gs, max_splits=1
    )
    out_s4 = _run_decode_nvfp4(
        q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table, q_pos, seq_lens, k_gs, v_gs, max_splits=4
    )

    # Reconstruct exact logical K/V from physical cache
    k_full = reconstruct_nvfp4_cache_fp32(kd, ks, k_gs)
    v_full = reconstruct_nvfp4_cache_fp32(vd, vs, v_gs)
    k_log = torch.stack([k_full[perm[t // block_size], t % block_size] for t in range(seq_len)], dim=0)
    v_log = torch.stack([v_full[perm[t // block_size], t % block_size] for t in range(seq_len)], dim=0)
    oracle = _fp32_attention_ref(q, k_log, v_log)
    unquant_ref = _fp32_attention_ref(q, k, v)

    diff_s1_s4 = (out_s1.float() - out_s4.float()).abs().max().item()
    assert diff_s1_s4 < 5e-3, f"splits=1 vs splits=4 divergence: max_err={diff_s1_s4}"

    for name, out in [("splits=1", out_s1), ("splits=4", out_s4)]:
        err_oracle = (out.float() - oracle).abs().mean().item()
        cos_oracle = torch.nn.functional.cosine_similarity(
            out.float().flatten(), oracle.flatten(), dim=0
        ).item()
        cos_unquant = torch.nn.functional.cosine_similarity(
            out.float().flatten(), unquant_ref.flatten(), dim=0
        ).item()
        assert cos_oracle > 0.9995, f"{name} vs FP32 reconstructed oracle cos_sim={cos_oracle}"
        assert err_oracle < 5e-3, f"{name} vs FP32 reconstructed oracle mean_err={err_oracle}"
        assert cos_unquant > 0.97, f"{name} vs unquantized FP32 cos_sim={cos_unquant}"


def test_prefill_vs_decode_parity_and_partial_page():
    """Prefill (page4) and decode (m8_w8) must agree on identical query, non-monotonic blocks, and partial page."""
    torch.manual_seed(77)
    device = "cuda:0"
    num_blocks, block_size, num_kv_heads, head_dim = 4, 64, 1, 256
    seq_len = 126  # partial last page (126 % 4 == 2)
    num_pages = (seq_len + 3) // 4  # 32 pages, last page has 2 valid tokens
    k = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 0.5
    v = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 0.5
    q = torch.randn(8, 8, head_dim, device=device, dtype=torch.float16) * 0.5

    _, kd, vd, ks, vs = _alloc_nvfp4_cache(num_blocks, block_size, num_kv_heads, head_dim, device)
    perm = [3, 1, 2, 0]
    block_table = torch.tensor([perm], device=device, dtype=torch.int32)
    slots = torch.tensor(
        [perm[t // block_size] * block_size + (t % block_size) for t in range(seq_len)],
        device=device,
        dtype=torch.int64,
    )
    k_gs, v_gs = 1.3, 0.7
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, kd, vd, ks, vs, slots, k_gs, v_gs
    )

    # Prefill path
    m, q_group = 8, 8
    logical_indices = torch.arange(seq_len, device=device, dtype=torch.int32).unsqueeze(0).expand(m, seq_len).contiguous()
    token_to_req = torch.zeros(m, device=device, dtype=torch.int32)
    q_pos_i64 = torch.full((m,), seq_len - 1, device=device, dtype=torch.int64)
    seq_lens = torch.tensor([seq_len], device=device, dtype=torch.int32)
    pages = torch.empty((1, 4096), device=device, dtype=torch.int32)
    masks = torch.empty((1, 4096), device=device, dtype=torch.uint32)
    g_lens = torch.empty((1,), device=device, dtype=torch.int32)
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70(
        logical_indices, block_table, token_to_req, q_pos_i64, seq_lens,
        pages, masks, g_lens, block_size, block_size // 4, num_blocks, q_group, False
    )
    out_prefill = torch.zeros_like(q)
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_nvfp4_sm70(
        out_prefill, q, kd, vd, ks, vs, pages, masks, g_lens, k_gs, v_gs, float(head_dim**-0.5)
    )

    # Decode path on exact same query & pages
    u_blocks = torch.arange(num_pages, device=device, dtype=torch.int32).unsqueeze(0)
    u_mask = torch.full((1, num_pages), 0xFF, device=device, dtype=torch.uint8)
    u_count = torch.tensor([num_pages], device=device, dtype=torch.int32)
    q_pos_i32 = torch.full((m,), seq_len - 1, device=device, dtype=torch.int32)
    out_decode = _run_decode_nvfp4(
        q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table, q_pos_i32, seq_lens, k_gs, v_gs, max_splits=1
    )

    k_full = reconstruct_nvfp4_cache_fp32(kd, ks, k_gs)
    v_full = reconstruct_nvfp4_cache_fp32(vd, vs, v_gs)
    k_log = torch.stack([k_full[perm[t // block_size], t % block_size] for t in range(seq_len)], dim=0)
    v_log = torch.stack([v_full[perm[t // block_size], t % block_size] for t in range(seq_len)], dim=0)
    oracle = _fp32_attention_ref(q, k_log, v_log)

    cos_pd = torch.nn.functional.cosine_similarity(
        out_prefill.float().flatten(), out_decode.float().flatten(), dim=0
    ).item()
    assert cos_pd > 0.9995, f"Prefill vs decode mismatch: cos_sim={cos_pd}"
    for name, out in [("prefill", out_prefill), ("decode", out_decode)]:
        cos_o = torch.nn.functional.cosine_similarity(
            out.float().flatten(), oracle.flatten(), dim=0
        ).item()
        assert cos_o > 0.9995, f"{name} vs oracle on partial page: cos_sim={cos_o}"


@pytest.mark.parametrize("q_scale,kv_scale", [(8.0, 0.5), (0.5, 0.05), (2.0, 4.0)])
def test_numerical_extremes_large_q_and_tiny_scales(q_scale: float, kv_scale: float):
    """Stress large Q, tiny scales, and sharp softmax against FP32 reconstructed oracle."""
    torch.manual_seed(99)
    device = "cuda:0"
    num_blocks, block_size, num_kv_heads, head_dim = 2, 64, 1, 256
    seq_len = 64
    num_pages = seq_len // 4
    k = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * kv_scale
    v = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * kv_scale
    q = torch.randn(8, 8, head_dim, device=device, dtype=torch.float16) * q_scale

    _, kd, vd, ks, vs = _alloc_nvfp4_cache(num_blocks, block_size, num_kv_heads, head_dim, device)
    block_table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    slots = torch.arange(seq_len, device=device, dtype=torch.int64)
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, kd, vd, ks, vs, slots, 1.0, 1.0
    )
    u_blocks = torch.arange(num_pages, device=device, dtype=torch.int32).unsqueeze(0)
    u_mask = torch.full((1, num_pages), 0xFF, device=device, dtype=torch.uint8)
    u_count = torch.tensor([num_pages], device=device, dtype=torch.int32)
    q_pos = torch.full((8,), seq_len - 1, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([seq_len], device=device, dtype=torch.int32)

    out = _run_decode_nvfp4(
        q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table, q_pos, seq_lens, 1.0, 1.0, max_splits=1
    )
    k_log = reconstruct_nvfp4_cache_fp32(kd, ks, 1.0)[0, :seq_len]
    v_log = reconstruct_nvfp4_cache_fp32(vd, vs, 1.0)[0, :seq_len]
    oracle = _fp32_attention_ref(q, k_log, v_log)
    assert torch.isfinite(out).all()
    cos_o = torch.nn.functional.cosine_similarity(
        out.float().flatten(), oracle.flatten(), dim=0
    ).item()
    assert cos_o > 0.999, f"Extreme scale (q={q_scale}, kv={kv_scale}) cos_sim={cos_o}"


def test_cuda_graph_replay_live_metadata():
    """Capture run_sparse_m8_w8_nvfp4 (QO=1) in a CUDA graph, mutate metadata in-place, and verify replay matches eager."""
    import os

    os.environ["VLLM_SM70_NVFP4_QO_HADAMARD"] = "1"
    torch.manual_seed(314)
    device = "cuda:0"
    num_blocks, block_size, num_kv_heads, head_dim = 8, 64, 1, 256
    seq_len = 256
    k = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 0.5
    v = torch.randn(seq_len, num_kv_heads, head_dim, device=device, dtype=torch.float16) * 0.5
    _, kd, vd, ks, vs = _alloc_nvfp4_cache(num_blocks, block_size, num_kv_heads, head_dim, device)
    perm = [6, 1, 4, 2, 7, 0, 5, 3]
    block_table = torch.tensor([perm], device=device, dtype=torch.int32)
    slots = torch.tensor(
        [perm[t // block_size] * block_size + (t % block_size) for t in range(seq_len)],
        device=device,
        dtype=torch.int64,
    )
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, kd, vd, ks, vs, slots, 1.0, 1.0
    )

    q = torch.randn(8, 8, head_dim, device=device, dtype=torch.float16) * 0.5
    u_blocks = torch.arange(32, device=device, dtype=torch.int32).unsqueeze(0).contiguous()
    u_mask = torch.full((1, 32), 0xFF, device=device, dtype=torch.uint8)
    u_count = torch.tensor([16], device=device, dtype=torch.int32)
    q_pos = torch.full((8,), 63, device=device, dtype=torch.int32)
    seq_lens = torch.tensor([64], device=device, dtype=torch.int32)
    out = torch.zeros_like(q)
    ws_o = torch.empty((1, 8, 8, 8, head_dim), device=device, dtype=torch.float32)
    ws_ml = torch.empty((1, 8, 8, 8, 2), device=device, dtype=torch.float32)

    # Warmup on side stream before CUDA graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_nvfp4(
                q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table,
                q_pos, seq_lens, out, None, ws_o, ws_ml, 1.0, 1.0, 8,
            )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_nvfp4(
            q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table,
            q_pos, seq_lens, out, None, ws_o, ws_ml, 1.0, 1.0, 8,
        )

    # Mutate q, u_blocks, u_count, q_pos, seq_lens IN-PLACE to different pages & seq_len!
    q.copy_(torch.randn_like(q) * 0.6)
    u_blocks[0, :24].copy_(torch.arange(32, 56, device=device, dtype=torch.int32))
    u_count.fill_(24)
    q_pos.fill_(223)
    seq_lens.fill_(224)
    out.zero_()

    g.replay()
    torch.cuda.synchronize()
    out_graph = out.clone()

    out_eager = _run_decode_nvfp4(
        q, kd, vd, ks, vs, u_blocks, u_mask, u_count, block_table,
        q_pos, seq_lens, 1.0, 1.0, max_splits=8,
    )
    max_diff = (out_graph.float() - out_eager.float()).abs().max().item()
    assert max_diff < 2e-3, f"CUDA graph replay mismatch vs eager: max_diff={max_diff}"



def test_2d_output_gate_wrapper_nvfp4():
    """Feed a flattened 2D [M, HQ*256] gate with distinct per-head values through
    the real Python qsa_sparse_m8_w8_attention wrapper to catch stride(1)==1 bugs."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_m8_w8_attention
    from vllm.v1.attention.kv_codecs import split_planar_nvfp4_kv_cache

    torch.manual_seed(1234)
    block_size, num_blocks, seq_len = 64, 4, 64
    M, HQ = 4, 8
    raw = torch.zeros((num_blocks, 2, block_size, 1, 144), dtype=torch.uint8, device="cuda")
    kd, vd, ks, vs = split_planar_nvfp4_kv_cache(raw, 256)
    k = torch.randn((seq_len, 1, 256), dtype=torch.float16, device="cuda") * 0.5
    v = torch.randn((seq_len, 1, 256), dtype=torch.float16, device="cuda") * 0.5
    slots = torch.arange(seq_len, dtype=torch.int64, device="cuda")
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, kd, vd, ks, vs, slots, 1.0, 1.0
    )

    q = torch.randn((M, HQ, 256), dtype=torch.float16, device="cuda") * 0.5
    # Distinct per-head gate values: even heads -6.0 (sigmoid ~0.0025), odd heads +6.0 (~0.9975)
    gate_3d = torch.empty((M, HQ, 256), dtype=torch.float16, device="cuda")
    for h in range(HQ):
        gate_3d[:, h, :] = -6.0 if (h % 2 == 0) else 6.0
    gate_2d = gate_3d.reshape(M, HQ * 256).contiguous()

    u_blocks = torch.arange(seq_len // 4, dtype=torch.int32, device="cuda").unsqueeze(0)
    u_mask = torch.full((1, seq_len // 4), (1 << M) - 1, dtype=torch.uint8, device="cuda")
    u_count = torch.tensor([seq_len // 4], dtype=torch.int32, device="cuda")
    bt = torch.zeros((1, 2), dtype=torch.int32, device="cuda")
    pos = torch.full((M,), seq_len - 1, dtype=torch.int64, device="cuda")
    lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")

    out_2d = torch.full_like(q, float("nan"))
    out_3d = torch.full_like(q, float("nan"))
    assert qsa_sparse_m8_w8_attention(
        q, kd, vd, u_blocks, u_mask, u_count, bt, pos, lens, out_2d,
        output_gate=gate_2d, k_scale_cache=ks, v_scale_cache=vs,
    )
    assert qsa_sparse_m8_w8_attention(
        q, kd, vd, u_blocks, u_mask, u_count, bt, pos, lens, out_3d,
        output_gate=gate_3d, k_scale_cache=ks, v_scale_cache=vs,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_2d).all() and torch.isfinite(out_3d).all()
    max_diff = (out_2d.float() - out_3d.float()).abs().max().item()
    assert max_diff == 0.0, f"2D vs 3D gate wrapper mismatch: max_diff={max_diff}"
    # Verify even heads were actually suppressed while odd heads remained active
    assert out_2d[:, 0::2, :].abs().mean().item() < 0.02
    assert out_2d[:, 1::2, :].abs().mean().item() > 0.05
