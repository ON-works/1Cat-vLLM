"""SM70 TurboQuant TQ4-NC (H_256 + Lloyd-Max + baked NC) QSA regression suite.

Covers:
1. Independent FP32 encoder oracle (nibble & scale validation) + independent FP32
   cache-byte decoder oracle (attention parity).
2. Forced !CoopMerge (B * HQ > coop_cap) vs CoopMerge (splits=1 and splits>1),
   nonuniform output gate, and NaN-prefilled output sentinel.
3. Launch-contract negative tests (BF16 rejection, explicit codec dispatch,
   num_blocks==2 layout ambiguity, writer stride/dtype validation).
4. Numerical boundaries: coherent Q (16x H_256/16 concentration), cancellation-heavy V
   (quantifying FP16 smem.Q prefill staging error), zero/near-zero/1e-4/5000 norms,
   masked tails, non-monotonic physical pages, G=4 & G=8 prefill vs decode parity.
5. CUDA Graph capture + replay with mutated page IDs & sequence lengths, and
   multi-request speculative verification (M_per_req=8) isolation parity.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import re
import torch

try:
    import pytest
except ImportError:
    class _MiniPytest:
        @staticmethod
        def skip(msg: str):
            raise RuntimeError(f"SKIP: {msg}")

        class mark:
            @staticmethod
            def parametrize(*args, **kwargs):
                return lambda fn: fn

        @staticmethod
        @contextlib.contextmanager
        def raises(exc_type, match: str | None = None):
            try:
                yield
            except exc_type as e:
                if match and not re.search(match, str(e)):
                    raise AssertionError(
                        f"Exception {e!r} did not match {match!r}"
                    ) from e
            else:
                raise AssertionError(f"Expected {exc_type.__name__} to be raised")

    pytest = _MiniPytest()

# Exact IEEE-754 FP64-solved symmetric 16-level N(0,1) Lloyd-Max positive centroids
_LM_C_FP32 = torch.tensor(
    [
        0.128428,
        0.388138,
        0.656880,
        0.942448,
        1.256258,
        1.617882,
        2.068447,
        2.730922,
    ],
    dtype=torch.float32,
)
_LM_THRESH_FP32 = torch.tensor(
    [0.258283, 0.522509, 0.799664, 1.099353, 1.437070, 1.843164, 2.399685],
    dtype=torch.float32,
)
_LM_C_FP16 = torch.tensor(
    [
        0.128418,
        0.388184,
        0.656738,
        0.942383,
        1.255859,
        1.618164,
        2.068359,
        2.730469,
    ],
    dtype=torch.float32,
)


def _fwht_256(x: torch.Tensor) -> torch.Tensor:
    """Unnormalized 256-point Walsh-Hadamard transform along last dim (FP32)."""
    y = x.float().clone()
    orig_shape = y.shape
    y = y.reshape(-1, 256)
    h = 1
    while h < 256:
        y = y.reshape(-1, 256 // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, 256)
        h *= 2
    return y.reshape(orig_shape)


def _ref_encode_tq4_nc(x_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 reference encoder matching quantize_cache_planar_tq4_sm70."""
    dev = x_fp16.device
    c32 = _LM_C_FP32.to(dev)
    t32 = _LM_THRESH_FP32.to(dev)
    x = x_fp16.float()
    norms = torch.linalg.vector_norm(x, dim=-1)  # [...,]
    small = norms < 1.0e-8
    u = torch.where(small.unsqueeze(-1), torch.zeros_like(x), x / norms.clamp_min(1.0e-8).unsqueeze(-1))
    y = _fwht_256(u)
    signs = (y < 0).to(torch.uint8)
    abs_y = y.abs()
    mags = torch.bucketize(abs_y, t32).to(torch.uint8)
    nibs = (signs << 3) | mags  # [..., 256]
    # Pack 8 nibbles per uint32 matching pack_fp32x8_to_tq4_sm70:
    # shift = ((i >> 1) * 4) + ((i & 1) * 16) for i in 0..7
    nibs_g = nibs.reshape(*x.shape[:-1], 32, 8).to(torch.int64)
    packed = torch.zeros((*x.shape[:-1], 32), dtype=torch.int64, device=dev)
    for i in range(8):
        shift = ((i >> 1) * 4) + ((i & 1) * 16)
        packed |= nibs_g[..., i] << shift
    packed_u8 = packed.to(torch.uint32).view(torch.uint8).reshape(*x.shape[:-1], 128)
    # Reconstructed rotated vector in FP32 for NC scale
    c_vals = c32[mags.long()] * torch.where(signs.bool(), -1.0, 1.0)
    sum_c2 = (c_vals * c_vals).sum(dim=-1).clamp_min(1.0e-12)
    s_nc = torch.where(small, torch.zeros_like(norms), norms * torch.rsqrt(sum_c2))
    packed_u8 = torch.where(small.unsqueeze(-1), torch.zeros_like(packed_u8), packed_u8)
    return packed_u8, s_nc.to(torch.float16)


def _ref_decode_tq4_bytes(data_u8: torch.Tensor, norm_f16: torch.Tensor) -> torch.Tensor:
    """Independent FP32 decoder of actual stored TQ4-NC cache bytes -> [..., 256]."""
    dev = data_u8.device
    c16 = _LM_C_FP16.to(dev)
    u32 = data_u8.contiguous().view(torch.uint32).to(torch.int64)  # [..., 32]
    nibs = []
    for i in range(8):
        shift = ((i >> 1) * 4) + ((i & 1) * 16)
        nibs.append((u32 >> shift) & 0xF)
    nibs_t = torch.stack(nibs, dim=-1).reshape(*data_u8.shape[:-1], 256)
    mags = nibs_t & 0x7
    signs = (nibs_t >> 3) & 1
    y_hat = c16[mags] * torch.where(signs.bool(), -1.0, 1.0)
    # Unrotate: x_hat = (s_nc / 16) * H_256(y_hat)
    x_hat = _fwht_256(y_hat) * (norm_f16.float().unsqueeze(-1) / 16.0)
    return x_hat


def _ref_sparse_attention_fp32(
    q: torch.Tensor,
    k_rec: torch.Tensor,
    v_rec: torch.Tensor,
    sel_tokens: list[list[int]],
    gate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 sparse attention on reconstructed K/V tokens [N_tok, 256]."""
    M, HQ, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = torch.zeros((M, HQ, D), dtype=torch.float32, device=q.device)
    qf = q.float()
    for m in range(M):
        idx = sel_tokens[m]
        if not idx:
            continue
        idx_t = torch.tensor(idx, dtype=torch.long, device=q.device)
        km = k_rec[idx_t]  # [S, 256]
        vm = v_rec[idx_t]  # [S, 256]
        scores = torch.matmul(qf[m], km.t()) * scale  # [HQ, S]
        probs = torch.softmax(scores, dim=-1)
        o = torch.matmul(probs, vm)  # [HQ, 256]
        if gate is not None:
            o = o * torch.sigmoid(gate[m].float())
        out[m] = o
    return out


def _require_sm70_ops():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cap = torch.cuda.get_device_capability()
    if cap != (7, 0):
        pytest.skip(f"SM70 required, got {cap}")
    importlib.import_module("vllm._sm70_qsa_indexer_C")
    importlib.import_module("vllm._sm70_qsa_device_C")
    importlib.import_module("vllm._sm70_flashnext_prefill_C")


def _alloc_tq4_cache(num_blocks: int, block_size: int, num_kv_heads: int = 1, layout: str = "N2BHD"):
    from vllm.v1.attention.kv_codecs import split_planar_tq4_kv_cache, tq4_planar_padded_head_size

    padded = tq4_planar_padded_head_size(256)
    shape = (
        (num_blocks, 2, block_size, num_kv_heads, padded)
        if layout == "N2BHD"
        else (2, num_blocks, block_size, num_kv_heads, padded)
    )
    raw = torch.zeros(shape, dtype=torch.uint8, device="cuda")
    kd, vd, kn, vn = split_planar_tq4_kv_cache(raw, 256, layout=layout)
    return raw, kd, vd, kn, vn


def _write_tokens_to_blocks(
    k: torch.Tensor,
    v: torch.Tensor,
    kd: torch.Tensor,
    vd: torch.Tensor,
    kn: torch.Tensor,
    vn: torch.Tensor,
    phys_blocks: list[int],
    block_size: int,
):
    """Write T tokens across non-monotonic physical blocks using the CUDA writer."""
    T = k.shape[0]
    slots = []
    for t in range(T):
        lb = t // block_size
        off = t % block_size
        slots.append(phys_blocks[lb] * block_size + off)
    slot_mapping = torch.tensor(slots, dtype=torch.int64, device="cuda")
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_tq4_sm70(
        k, v, kd, vd, kn, vn, slot_mapping
    )
    return slot_mapping


def _make_decode_union(
    B: int,
    M_per_req: int,
    seq_lens: list[int],
    block_size: int,
    phys_blocks_per_req: list[list[int]],
    max_u_blocks: int = 64,
):
    """Build valid direct-union metadata selecting all 4-token pages up to seq_len."""
    max_lb = max(len(pb) for pb in phys_blocks_per_req)
    bt = torch.zeros((B, max_lb), dtype=torch.int32, device="cuda")
    for b, pb in enumerate(phys_blocks_per_req):
        bt[b, : len(pb)] = torch.tensor(pb, dtype=torch.int32, device="cuda")

    u_blocks = torch.full((B, max_u_blocks), -1, dtype=torch.int32, device="cuda")
    u_mask = torch.zeros((B, max_u_blocks), dtype=torch.uint8, device="cuda")
    u_count = torch.zeros((B,), dtype=torch.int32, device="cuda")
    positions = torch.zeros((B * M_per_req,), dtype=torch.int64, device="cuda")
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")

    sel_per_row: list[list[int]] = []
    for b in range(B):
        sl = seq_lens[b]
        n_pages = (sl + 3) // 4
        assert n_pages <= max_u_blocks
        u_count[b] = n_pages
        for p in range(n_pages):
            u_blocks[b, p] = p  # logical 4-token page index
            u_mask[b, p] = (1 << M_per_req) - 1
        for r in range(M_per_req):
            pos = sl - M_per_req + r
            positions[b * M_per_req + r] = pos
            # Causal visibility up to pos inclusive
            sel_per_row.append(list(range(0, min(pos + 1, sl))))
    return u_blocks, u_mask, u_count, bt, positions, lengths, sel_per_row


def test_encoder_oracle_and_extreme_norms():
    """Validate CUDA writer nibbles & scales against independent FP32 encoder."""
    _require_sm70_ops()
    torch.manual_seed(42)
    T = 16
    k = torch.randn((T, 1, 256), dtype=torch.float16, device="cuda")
    v = torch.randn((T, 1, 256), dtype=torch.float16, device="cuda")
    # Inject edge-case norms: zero, near-zero, 1e-4, 5000, coherent all-ones
    k[0].zero_()
    v[0].zero_()
    k[1].fill_(1e-10)
    v[1].fill_(1e-10)
    k[2] = (torch.randn(256, device="cuda") / 16.0 * 1e-4).to(torch.float16)
    v[2] = (torch.randn(256, device="cuda") / 16.0 * 1e-4).to(torch.float16)
    k[3] = (torch.randn(256, device="cuda") / 16.0 * 5000.0).to(torch.float16)
    v[3] = (torch.randn(256, device="cuda") / 16.0 * 5000.0).to(torch.float16)
    k[4].fill_(1.0)  # Coherent: H_256 concentrates all energy in coord 0
    v[4].fill_(-2.0)

    _, kd, vd, kn, vn = _alloc_tq4_cache(4, 64, 1)
    slots = torch.arange(T, dtype=torch.int64, device="cuda")
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_tq4_sm70(
        k, v, kd, vd, kn, vn, slots
    )
    ref_kd, ref_kn = _ref_encode_tq4_nc(k)
    ref_vd, ref_vn = _ref_encode_tq4_nc(v)

    got_kd = kd[0, :T]
    got_kn = kn[0, :T]
    got_vd = vd[0, :T]
    got_vn = vn[0, :T]

    assert torch.isfinite(got_kn).all() and torch.isfinite(got_vn).all()
    assert got_kn[0].item() == 0.0 and got_kn[1].item() == 0.0
    assert (got_kd[0] == 0).all() and (got_kd[1] == 0).all()
    # Allow at most tiny FP32 rounding boundary flips (<0.5% of bytes) and tight scale match
    k_byte_match = (got_kd == ref_kd).float().mean().item()
    v_byte_match = (got_vd == ref_vd).float().mean().item()
    assert k_byte_match > 0.995, f"K byte match too low: {k_byte_match}"
    assert v_byte_match > 0.995, f"V byte match too low: {v_byte_match}"
    rel_kn = (got_kn.float() - ref_kn.float()).abs() / ref_kn.float().abs().clamp_min(1e-6)
    rel_vn = (got_vn.float() - ref_vn.float()).abs() / ref_vn.float().abs().clamp_min(1e-6)
    assert rel_kn.max().item() < 5e-3, f"K norm rel err: {rel_kn.max().item()}"
    assert rel_vn.max().item() < 5e-3, f"V norm rel err: {rel_vn.max().item()}"


def test_layout_ambiguity_and_launch_contracts():
    """Verify num_blocks==2 ambiguity rejection, BF16 rejection, and explicit codec dispatch."""
    _require_sm70_ops()
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_m8_w8_attention
    from vllm.v1.attention.kv_codecs import split_planar_tq4_kv_cache

    # 1. num_blocks == 2 ambiguity
    ambig = torch.zeros((2, 2, 64, 1, 130), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="Ambiguous"):
        split_planar_tq4_kv_cache(ambig, 256)
    kd, vd, kn, vn = split_planar_tq4_kv_cache(ambig, 256, layout="N2BHD")
    assert kd.shape == (2, 64, 1, 128) and kn.shape == (2, 64, 1)
    kd2, vd2, kn2, vn2 = split_planar_tq4_kv_cache(ambig, 256, layout="2NBHD")
    assert kd2.shape == (2, 64, 1, 128) and kn2.shape == (2, 64, 1)

    # 2. BF16 rejection at C++ decode launcher
    q_bf16 = torch.randn((1, 8, 256), dtype=torch.bfloat16, device="cuda")
    out_bf16 = torch.empty_like(q_bf16)
    u_b = torch.zeros((1, 16), dtype=torch.int32, device="cuda")
    u_m = torch.ones((1, 16), dtype=torch.uint8, device="cuda")
    u_c = torch.ones((1,), dtype=torch.int32, device="cuda")
    bt = torch.zeros((1, 4), dtype=torch.int32, device="cuda")
    pos = torch.zeros((1,), dtype=torch.int64, device="cuda")
    lens = torch.full((1,), 4, dtype=torch.int32, device="cuda")
    ws_o = torch.empty(1 * 8 * 8 * 8 * 256, dtype=torch.float16, device="cuda")
    ws_ml = torch.empty(1 * 8 * 8 * 8 * 2, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="FP16 Q"):
        torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
            q_bf16, kd, vd, kn, vn, u_b, u_m, u_c, bt, pos, lens, out_bf16, None, ws_o, ws_ml, 4
        )

    # 3. BF16 gate rejection
    q_fp16 = q_bf16.half()
    out_fp16 = torch.empty_like(q_fp16)
    with pytest.raises(RuntimeError, match="FP16 gate"):
        torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
            q_fp16, kd, vd, kn, vn, u_b, u_m, u_c, bt, pos, lens, out_fp16, q_bf16, ws_o, ws_ml, 4
        )

    # 4. Explicit codec dispatch: passing FP16 norm caches with kv_cache_dtype="nvfp4" MUST fail
    with pytest.raises(ValueError, match="uint8 scale caches"):
        qsa_sparse_m8_w8_attention(
            q_fp16, kd, vd, u_b, u_m, u_c, bt, pos, lens, out_fp16,
            k_scale_cache=kn, v_scale_cache=vn, kv_cache_dtype="nvfp4",
        )

    # 5. Writer rejects BF16 K/V
    k_bf16 = torch.randn((4, 1, 256), dtype=torch.bfloat16, device="cuda")
    slots = torch.arange(4, dtype=torch.int64, device="cuda")
    with pytest.raises(RuntimeError, match="FP16 K/V"):
        torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_tq4_sm70(
            k_bf16, k_bf16, kd, vd, kn, vn, slots
        )


@pytest.mark.parametrize(
    "case_name,B,HQ,M_per_req,req_splits,expect_coop",
    [
        ("coop_single_split", 1, 8, 4, 1, 1),
        ("coop_multi_split", 1, 8, 4, 8, 1),
        ("forced_noncoop_multi_split", 8, 32, 2, 8, 0),
    ],
)
def test_decode_coop_and_forced_noncoop_with_sentinel_and_gate(
    case_name: str, B: int, HQ: int, M_per_req: int, req_splits: int, expect_coop: int
):
    """Force and assert CoopMerge (splits=1, splits=8) AND !CoopMerge (B*HQ > coop_cap).

    Prefills out with NaN sentinel and applies nonuniform sigmoid output gate.
    """
    _require_sm70_ops()
    torch.manual_seed(101 + B * 17 + req_splits)
    block_size = 64
    seq_lens = [128 + (b % 3) * 16 + (b % 4) * 3 for b in range(B)]  # includes masked tails!
    max_seq = max(seq_lens)
    blocks_per_req = (max_seq + block_size - 1) // block_size
    total_blocks = B * blocks_per_req + 4
    _, kd, vd, kn, vn = _alloc_tq4_cache(total_blocks, block_size, 1)

    # Non-monotonic physical block assignment
    perm = torch.randperm(total_blocks).tolist()
    phys_per_req = []
    k_rec_per_req = []
    v_rec_per_req = []
    cursor = 0
    for b in range(B):
        sl = seq_lens[b]
        nb = (sl + block_size - 1) // block_size
        pb = perm[cursor : cursor + nb]
        cursor += nb
        phys_per_req.append(pb)
        kb = torch.randn((sl, 1, 256), dtype=torch.float16, device="cuda") * 0.7
        vb = torch.randn((sl, 1, 256), dtype=torch.float16, device="cuda") * 0.7
        _write_tokens_to_blocks(kb, vb, kd, vd, kn, vn, pb, block_size)
        # Reconstruct from ACTUAL stored bytes
        k_toks, v_toks = [], []
        for t in range(sl):
            blk = pb[t // block_size]
            off = t % block_size
            k_toks.append(_ref_decode_tq4_bytes(kd[blk, off, 0], kn[blk, off, 0]))
            v_toks.append(_ref_decode_tq4_bytes(vd[blk, off, 0], vn[blk, off, 0]))
        k_rec_per_req.append(torch.stack(k_toks, dim=0))
        v_rec_per_req.append(torch.stack(v_toks, dim=0))

    u_b, u_m, u_c, bt, pos, lens, sel_rows = _make_decode_union(
        B, M_per_req, seq_lens, block_size, phys_per_req, max_u_blocks=64
    )
    q = torch.randn((B * M_per_req, HQ, 256), dtype=torch.float16, device="cuda") * 0.5
    gate = torch.randn((B * M_per_req, HQ, 256), dtype=torch.float16, device="cuda") * 1.5
    # Prefill out with NaN sentinel to prove every element is overwritten!
    out = torch.full_like(q, float("nan"))
    ws_o = torch.empty(B * HQ * 8 * req_splits * 256, dtype=torch.float16, device="cuda")
    ws_ml = torch.empty(B * HQ * 8 * req_splits * 2, dtype=torch.float32, device="cuda")

    torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
        q, kd, vd, kn, vn, u_b, u_m, u_c, bt, pos, lens, out, gate, ws_o, ws_ml, req_splits
    )
    torch.cuda.synchronize()
    info = torch.ops.vllm_sm70_qsa_device.tq4_last_launch_info()
    got_B, got_HQ, got_req_s, got_eff_s, coop_cap, got_coop = info
    assert got_B == B and got_HQ == HQ and got_req_s == req_splits
    assert got_coop == expect_coop, (
        f"[{case_name}] expected coop={expect_coop}, got info={info}"
    )
    if req_splits == 1:
        assert got_eff_s == 1
    else:
        assert got_eff_s > 1

    # Assert zero NaN/Inf sentinels remain
    assert torch.isfinite(out).all(), f"[{case_name}] non-finite outputs found!"

    # Compare per-request against independent FP32 reconstructed-cache oracle
    for b in range(B):
        r0 = b * M_per_req
        r1 = r0 + M_per_req
        ref_b = _ref_sparse_attention_fp32(
            q[r0:r1], k_rec_per_req[b], v_rec_per_req[b], sel_rows[r0:r1], gate[r0:r1]
        )
        got_b = out[r0:r1].float()
        cos = torch.nn.functional.cosine_similarity(
            got_b.reshape(-1), ref_b.reshape(-1), dim=0
        ).item()
        max_err = (got_b - ref_b).abs().max().item()
        assert cos > 0.9999, f"[{case_name}] req {b} cos={cos:.6f}"
        assert max_err < 1.5e-2, f"[{case_name}] req {b} max_err={max_err:.6f}"


@pytest.mark.parametrize("G", [4, 8])
def test_prefill_g4_g8_numerical_boundaries_and_decode_parity(G: int):
    """Test G=4 & G=8 prefill on coherent Q, cancellation-heavy V, masked tails,
    non-monotonic blocks, and compare prefill vs decode vs FP32 oracle."""
    _require_sm70_ops()
    torch.manual_seed(303 + G)
    block_size = 64
    seq_len = 139  # masked tail (not divisible by 4 or 64)
    q_group = 16 if G == 4 else 8
    M = q_group
    HQ = G
    num_blocks = 8
    _, kd, vd, kn, vn = _alloc_tq4_cache(num_blocks, block_size, 1)
    phys = [5, 2, 7]
    k = torch.randn((seq_len, 1, 256), dtype=torch.float16, device="cuda") * 0.6
    v = torch.randn((seq_len, 1, 256), dtype=torch.float16, device="cuda") * 0.6
    # Cancellation-heavy V on half the tokens (large alternating sign)
    v[0:40:2] = 20.0
    v[1:40:2] = -20.0
    # Extreme norm tokens
    k[50] = (torch.randn(256, device="cuda") / 16.0 * 1e-4).to(torch.float16)
    v[50] = (torch.randn(256, device="cuda") / 16.0 * 1e-4).to(torch.float16)
    k[51] = (torch.randn(256, device="cuda") / 16.0 * 5000.0).to(torch.float16)
    v[51] = (torch.randn(256, device="cuda") / 16.0 * 5000.0).to(torch.float16)
    k[52].zero_()
    v[52].zero_()

    _write_tokens_to_blocks(k, v, kd, vd, kn, vn, phys, block_size)

    k_rec = torch.stack(
        [_ref_decode_tq4_bytes(kd[phys[t // block_size], t % block_size, 0], kn[phys[t // block_size], t % block_size, 0]) for t in range(seq_len)],
        dim=0,
    )
    v_rec = torch.stack(
        [_ref_decode_tq4_bytes(vd[phys[t // block_size], t % block_size, 0], vn[phys[t // block_size], t % block_size, 0]) for t in range(seq_len)],
        dim=0,
    )

    q = torch.randn((M, HQ, 256), dtype=torch.float16, device="cuda") * 0.5
    # Row 0: coherent Q (all 1.0 -> H_256/16 puts 16.0 in coord 0, well within FP16)
    q[0].fill_(1.0)

    # Plan all tokens for each query row
    n_pages = (seq_len + 3) // 4
    sel_width = n_pages * 4
    logical_indices = torch.full((M, sel_width), -1, dtype=torch.int32, device="cuda")
    for r in range(M):
        logical_indices[r, :seq_len] = torch.arange(seq_len, dtype=torch.int32, device="cuda")
    bt = torch.tensor([phys], dtype=torch.int32, device="cuda")
    token_to_req = torch.zeros((M,), dtype=torch.int32, device="cuda")
    q_pos = torch.full((M,), seq_len - 1, dtype=torch.int64, device="cuda")
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device="cuda")

    pages = torch.empty((1, 4096), dtype=torch.int32, device="cuda")
    mask_dtype = torch.int64 if q_group == 16 else torch.int32
    masks = torch.empty((1, 4096), dtype=mask_dtype, device="cuda")
    g_lens = torch.empty((1,), dtype=torch.int32, device="cuda")
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70(
        logical_indices, bt, token_to_req, q_pos, seq_lens,
        pages, masks, g_lens, block_size, block_size // 4, num_blocks, q_group, True
    )

    out_pf = torch.full_like(q, float("nan"))
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_tq4_sm70(
        out_pf, q, kd, vd, kn, vn, pages, masks, g_lens, 256.0 ** -0.5
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_pf).all(), f"[G={G}] prefill produced non-finite output!"

    sel_rows = [list(range(seq_len)) for _ in range(M)]
    ref = _ref_sparse_attention_fp32(q, k_rec, v_rec, sel_rows, None)
    cos = torch.nn.functional.cosine_similarity(
        out_pf.float().reshape(-1), ref.reshape(-1), dim=0
    ).item()
    max_err = (out_pf.float() - ref).abs().max().item()
    ref_max = ref.abs().max().item()
    assert cos > 0.9995, f"[G={G}] prefill cos={cos:.6f}, max_err={max_err:.6f}"
    # At ref ~950 (from norm=5000 token), 1 FP16 ULP is 0.5; allow 2 ULPs + staging margin
    assert max_err < max(0.08, 0.002 * ref_max), (
        f"[G={G}] prefill max_err={max_err:.6f} (ref_max={ref_max:.2f})"
    )

    # Prefill-vs-decode parity on first 8 rows (M=8, G=8 or G=4)
    u_b, u_m, u_c, bt_d, pos_d, lens_d, _ = _make_decode_union(
        1, 8, [seq_len], block_size, [phys], max_u_blocks=64
    )
    # Match q_pos = seq_len - 1 for all 8 rows so both attend to identical keys 0..seq_len-1
    pos_d.fill_(seq_len - 1)
    out_dec = torch.full((8, HQ, 256), float("nan"), dtype=torch.float16, device="cuda")
    ws_o = torch.empty(1 * HQ * 8 * 8 * 256, dtype=torch.float16, device="cuda")
    ws_ml = torch.empty(1 * HQ * 8 * 8 * 2, dtype=torch.float32, device="cuda")
    torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
        q[:8], kd, vd, kn, vn, u_b, u_m, u_c, bt_d, pos_d, lens_d, out_dec, None, ws_o, ws_ml, 8
    )
    torch.cuda.synchronize()
    pd_cos = torch.nn.functional.cosine_similarity(
        out_pf[:8].float().reshape(-1), out_dec.float().reshape(-1), dim=0
    ).item()
    assert pd_cos > 0.9995, f"[G={G}] prefill-vs-decode cos={pd_cos:.6f}"


def test_cuda_graph_replay_live_metadata_and_spec_verify_isolation():
    """Capture run_sparse_m8_w8_tq4 in a CUDA graph, mutate page IDs & seq_lens,
    replay, and verify exact parity vs eager; also test B=2 M_per_req=8 isolation."""
    _require_sm70_ops()
    torch.manual_seed(707)
    block_size = 64
    num_blocks = 16
    _, kd, vd, kn, vn = _alloc_tq4_cache(num_blocks, block_size, 1)
    # Fill all 16 blocks with distinct random data
    k_all = torch.randn((num_blocks * block_size, 1, 256), dtype=torch.float16, device="cuda") * 0.5
    v_all = torch.randn((num_blocks * block_size, 1, 256), dtype=torch.float16, device="cuda") * 0.5
    slots_all = torch.arange(num_blocks * block_size, dtype=torch.int64, device="cuda")
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_tq4_sm70(
        k_all, v_all, kd, vd, kn, vn, slots_all
    )

    B, HQ, M_per_req, splits = 2, 8, 8, 8
    q = torch.randn((B * M_per_req, HQ, 256), dtype=torch.float16, device="cuda") * 0.5
    gate = torch.randn((B * M_per_req, HQ, 256), dtype=torch.float16, device="cuda")
    out_graph = torch.empty_like(q)
    ws_o = torch.empty(B * HQ * 8 * splits * 256, dtype=torch.float16, device="cuda")
    ws_ml = torch.empty(B * HQ * 8 * splits * 2, dtype=torch.float32, device="cuda")

    # Capture-time metadata: req0 uses blocks [0, 1] len=100; req1 uses blocks [2, 3] len=120
    u_b, u_m, u_c, bt, pos, lens, _ = _make_decode_union(
        B, M_per_req, [100, 120], block_size, [[0, 1, 0], [2, 3, 0]], max_u_blocks=64
    )

    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
            q, kd, vd, kn, vn, u_b, u_m, u_c, bt, pos, lens, out_graph, gate, ws_o, ws_ml, splits
        )
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
            q, kd, vd, kn, vn, u_b, u_m, u_c, bt, pos, lens, out_graph, gate, ws_o, ws_ml, splits
        )
    out_capture = out_graph.clone()

    # Mutate metadata in-place: req0 -> blocks [9, 4, 11] len=173; req1 -> blocks [14, 6, 1] len=145
    u_b2, u_m2, u_c2, bt2, pos2, lens2, _ = _make_decode_union(
        B, M_per_req, [173, 145], block_size, [[9, 4, 11], [14, 6, 1]], max_u_blocks=64
    )
    u_b.copy_(u_b2)
    u_m.copy_(u_m2)
    u_c.copy_(u_c2)
    bt.copy_(bt2)
    pos.copy_(pos2)
    lens.copy_(lens2)
    q.normal_(0, 0.5)

    g.replay()
    torch.cuda.synchronize()
    out_replayed = out_graph.clone()

    # Compare replayed graph output against eager on mutated inputs
    out_eager = torch.empty_like(q)
    torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
        q, kd, vd, kn, vn, u_b, u_m, u_c, bt, pos, lens, out_eager, gate, ws_o, ws_ml, splits
    )
    torch.cuda.synchronize()

    assert (out_replayed - out_capture).abs().max().item() > 1e-2, "Graph did not read mutated metadata!"
    max_diff = (out_replayed.float() - out_eager.float()).abs().max().item()
    assert max_diff <= 1e-3, f"Graph replay vs eager max_diff={max_diff}"

    # Also verify B=2 speculative verification isolation: each req matches B=1 isolated run
    for b in range(B):
        r0, r1 = b * M_per_req, (b + 1) * M_per_req
        out_iso = torch.empty((M_per_req, HQ, 256), dtype=torch.float16, device="cuda")
        torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
            q[r0:r1], kd, vd, kn, vn,
            u_b[b : b + 1], u_m[b : b + 1], u_c[b : b + 1],
            bt[b : b + 1], pos[r0:r1], lens[b : b + 1],
            out_iso, gate[r0:r1], ws_o, ws_ml, splits,
        )
        torch.cuda.synchronize()
        iso_diff = (out_eager[r0:r1].float() - out_iso.float()).abs().max().item()
        assert iso_diff <= 1e-3, f"Req {b} B=2 vs B=1 isolation diff={iso_diff}"


def test_prefill_fp16_staging_vs_decode_fp32_cancellation_and_coherent_q():
    """Isolate FP16 smem.Q prefill staging error on cancellation-heavy V and coherent Q
    by comparing prefill (FP16 staging) vs decode (FP32 staging) vs FP32 oracle."""
    _require_sm70_ops()
    torch.manual_seed(909)
    block_size = 64
    seq_len = 64
    M, HQ = 8, 8
    _, kd, vd, kn, vn = _alloc_tq4_cache(4, block_size, 1)
    phys = [2]
    # Nearly uniform keys so softmax weights are ~1/64, maximizing V cancellation!
    k = torch.randn((seq_len, 1, 256), dtype=torch.float16, device="cuda") * 0.05
    v = torch.zeros((seq_len, 1, 256), dtype=torch.float16, device="cuda")
    # Pairs of +25.0 and -25.0 plus a tiny 0.05 signal
    base = torch.randn((seq_len // 2, 1, 256), dtype=torch.float16, device="cuda") * 25.0
    v[0::2] = base + 0.05
    v[1::2] = -base + 0.05
    _write_tokens_to_blocks(k, v, kd, vd, kn, vn, phys, block_size)

    k_rec = torch.stack([_ref_decode_tq4_bytes(kd[2, t, 0], kn[2, t, 0]) for t in range(seq_len)])
    v_rec = torch.stack([_ref_decode_tq4_bytes(vd[2, t, 0], vn[2, t, 0]) for t in range(seq_len)])

    q = torch.randn((M, HQ, 256), dtype=torch.float16, device="cuda") * 0.5
    # Coherent Q row: all +1.0 (H_256/16 puts +16.0 in coord 0)
    q[0].fill_(1.0)
    # Coherent Q row near FP16 headroom: all +64.0 (H_256/16 puts +1024.0 in coord 0)
    q[1].fill_(64.0)

    logical_indices = torch.arange(seq_len, dtype=torch.int32, device="cuda").unsqueeze(0).expand(M, -1).contiguous()
    bt = torch.tensor([phys], dtype=torch.int32, device="cuda")
    pages = torch.empty((1, 4096), dtype=torch.int32, device="cuda")
    masks = torch.empty((1, 4096), dtype=torch.int32, device="cuda")
    g_lens = torch.empty((1,), dtype=torch.int32, device="cuda")
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_plan_sm70(
        logical_indices, bt, torch.zeros((M,), dtype=torch.int32, device="cuda"),
        torch.full((M,), seq_len - 1, dtype=torch.int64, device="cuda"),
        torch.tensor([seq_len], dtype=torch.int32, device="cuda"),
        pages, masks, g_lens, block_size, block_size // 4, 4, 8, True,
    )
    out_pf = torch.full_like(q, float("nan"))
    torch.ops.vllm_sm70_fn_prefill.qsa_sparse_page4_fwd_d256_tq4_sm70(
        out_pf, q, kd, vd, kn, vn, pages, masks, g_lens, 256.0 ** -0.5
    )

    u_b, u_m, u_c, bt_d, pos_d, lens_d, _ = _make_decode_union(1, 8, [seq_len], block_size, [phys], 64)
    pos_d.fill_(seq_len - 1)
    out_dec = torch.full_like(q, float("nan"))
    ws_o = torch.empty(1 * HQ * 8 * 8 * 256, dtype=torch.float16, device="cuda")
    ws_ml = torch.empty(1 * HQ * 8 * 8 * 2, dtype=torch.float32, device="cuda")
    torch.ops.vllm_sm70_qsa_device.run_sparse_m8_w8_tq4(
        q, kd, vd, kn, vn, u_b, u_m, u_c, bt_d, pos_d, lens_d, out_dec, None, ws_o, ws_ml, 8
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_pf).all() and torch.isfinite(out_dec).all()

    ref = _ref_sparse_attention_fp32(q, k_rec, v_rec, [list(range(seq_len))] * M, None)
    pf_err = (out_pf.float() - ref).abs()
    dec_err = (out_dec.float() - ref).abs()
    print(
        f"  [staging-audit] prefill_max_err={pf_err.max().item():.5f} "
        f"(mean={pf_err.mean().item():.5f}), "
        f"decode_max_err={dec_err.max().item():.5f} "
        f"(mean={dec_err.mean().item():.5f})",
        flush=True,
    )
    assert pf_err.mean().item() < 0.01 and dec_err.mean().item() < 0.01
    assert abs(pf_err.mean().item() - dec_err.mean().item()) < 1e-3
    assert pf_err.max().item() < 0.20 and dec_err.max().item() < 0.20


def test_2d_output_gate_wrapper_both_codecs():
    """Feed a flattened 2D [M, HQ*256] gate with distinct per-head values through
    the real Python qsa_sparse_m8_w8_attention wrapper for BOTH tq4_nc and nvfp4."""
    _require_sm70_ops()
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_m8_w8_attention
    from vllm.v1.attention.kv_codecs import split_planar_nvfp4_kv_cache

    torch.manual_seed(1234)
    block_size, num_blocks, seq_len = 64, 4, 64
    M, HQ = 4, 8
    k = torch.randn((seq_len, 1, 256), dtype=torch.float16, device="cuda") * 0.5
    v = torch.randn((seq_len, 1, 256), dtype=torch.float16, device="cuda") * 0.5
    slots = torch.arange(seq_len, dtype=torch.int64, device="cuda")
    q = torch.randn((M, HQ, 256), dtype=torch.float16, device="cuda") * 0.5

    # Distinct per-head gate values: even heads -6.0 (~0.0025), odd heads +6.0 (~0.9975)
    gate_3d = torch.empty((M, HQ, 256), dtype=torch.float16, device="cuda")
    for h in range(HQ):
        gate_3d[:, h, :] = -6.0 if (h % 2 == 0) else 6.0
    gate_2d = gate_3d.reshape(M, HQ * 256).contiguous()

    u_b, u_m, u_c, bt, pos, lens, sel_rows = _make_decode_union(
        1, M, [seq_len], block_size, [[0]], max_u_blocks=16
    )
    pos.fill_(seq_len - 1)
    sel_rows = [list(range(seq_len)) for _ in range(M)]

    # 1. TQ4-NC via Python wrapper + FP32 oracle check
    _, kd_t, vd_t, kn_t, vn_t = _alloc_tq4_cache(num_blocks, block_size, 1)
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_tq4_sm70(
        k, v, kd_t, vd_t, kn_t, vn_t, slots
    )
    out_t2 = torch.full_like(q, float("nan"))
    out_t3 = torch.full_like(q, float("nan"))
    assert qsa_sparse_m8_w8_attention(
        q, kd_t, vd_t, u_b, u_m, u_c, bt, pos, lens, out_t2,
        output_gate=gate_2d, k_scale_cache=kn_t, v_scale_cache=vn_t,
        kv_cache_dtype="tq4_nc",
    )
    assert qsa_sparse_m8_w8_attention(
        q, kd_t, vd_t, u_b, u_m, u_c, bt, pos, lens, out_t3,
        output_gate=gate_3d, k_scale_cache=kn_t, v_scale_cache=vn_t,
        kv_cache_dtype="tq4_nc",
    )
    torch.cuda.synchronize()
    assert (out_t2.float() - out_t3.float()).abs().max().item() == 0.0
    k_rec = torch.stack([_ref_decode_tq4_bytes(kd_t[0, t, 0], kn_t[0, t, 0]) for t in range(seq_len)])
    v_rec = torch.stack([_ref_decode_tq4_bytes(vd_t[0, t, 0], vn_t[0, t, 0]) for t in range(seq_len)])
    ref = _ref_sparse_attention_fp32(q, k_rec, v_rec, sel_rows, gate_3d)
    assert (out_t2.float() - ref).abs().max().item() < 5e-3
    assert out_t2[:, 0::2, :].abs().mean().item() < 0.02
    assert out_t2[:, 1::2, :].abs().mean().item() > 0.05

    # 2. NVFP4 via Python wrapper
    raw_n = torch.zeros((num_blocks, 2, block_size, 1, 144), dtype=torch.uint8, device="cuda")
    kd_n, vd_n, ks_n, vs_n = split_planar_nvfp4_kv_cache(raw_n, 256)
    torch.ops.vllm_sm70_qsa_indexer.quantize_cache_planar_nvfp4_sm70(
        k, v, kd_n, vd_n, ks_n, vs_n, slots, 1.0, 1.0
    )
    out_n2 = torch.full_like(q, float("nan"))
    out_n3 = torch.full_like(q, float("nan"))
    assert qsa_sparse_m8_w8_attention(
        q, kd_n, vd_n, u_b, u_m, u_c, bt, pos, lens, out_n2,
        output_gate=gate_2d, k_scale_cache=ks_n, v_scale_cache=vs_n,
        kv_cache_dtype="nvfp4",
    )
    assert qsa_sparse_m8_w8_attention(
        q, kd_n, vd_n, u_b, u_m, u_c, bt, pos, lens, out_n3,
        output_gate=gate_3d, k_scale_cache=ks_n, v_scale_cache=vs_n,
        kv_cache_dtype="nvfp4",
    )
    torch.cuda.synchronize()
    assert (out_n2.float() - out_n3.float()).abs().max().item() == 0.0
    assert out_n2[:, 0::2, :].abs().mean().item() < 0.02
    assert out_n2[:, 1::2, :].abs().mean().item() > 0.05


if __name__ == "__main__":
    tests = [
        ("test_encoder_oracle_and_extreme_norms", test_encoder_oracle_and_extreme_norms),
        ("test_layout_ambiguity_and_launch_contracts", test_layout_ambiguity_and_launch_contracts),
        ("coop_single_split", lambda: test_decode_coop_and_forced_noncoop_with_sentinel_and_gate("coop_single_split", 1, 8, 4, 1, 1)),
        ("coop_multi_split", lambda: test_decode_coop_and_forced_noncoop_with_sentinel_and_gate("coop_multi_split", 1, 8, 4, 8, 1)),
        ("forced_noncoop_multi_split", lambda: test_decode_coop_and_forced_noncoop_with_sentinel_and_gate("forced_noncoop_multi_split", 8, 32, 2, 8, 0)),
        ("prefill_G4", lambda: test_prefill_g4_g8_numerical_boundaries_and_decode_parity(4)),
        ("prefill_G8", lambda: test_prefill_g4_g8_numerical_boundaries_and_decode_parity(8)),
        ("prefill_fp16_staging_vs_decode_fp32", test_prefill_fp16_staging_vs_decode_fp32_cancellation_and_coherent_q),
        ("cuda_graph_replay_and_spec_isolation", test_cuda_graph_replay_live_metadata_and_spec_verify_isolation),
        ("2d_output_gate_wrapper_both_codecs", test_2d_output_gate_wrapper_both_codecs),
    ]
    for name, fn in tests:
        fn()
        print(f"PASS: {name}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} TQ4-NC REGRESSION TESTS PASSED!")
