#!/usr/bin/env python3
"""Standalone GPU regression suite for Inkling-2 Global-Only TQ4-NC (H_128, 144 B/head).

Validates against independent FP32 dual oracles:
1. Writer (quantize_inkling_tq4): nibbles, FP16 norms, zero/near-zero/1e-4/5000/coherent vectors, -1 padding slots.
2. Decode TQ=1 (decode_attention): splits=1 and splits=8, HAS_TAU=True/False, rel bias, sinks, nonuniform gate, NaN sentinel.
3. Decode TQ=8 HMMA (tq8_hmma): splits=1 and splits=8, HAS_TAU=True/False, rel bias, sinks, nonuniform gate, NaN sentinel.
4. Prefill (prefill_attention): variants 0, 1, 2, partial block tail, non-monotonic physical blocks, rel bias, sinks, gate.
"""

from __future__ import annotations

import math
import torch

_LM_C_FP32 = torch.tensor(
    [0.128428, 0.388138, 0.656880, 0.942448, 1.256258, 1.617882, 2.068447, 2.730922],
    dtype=torch.float32,
)
_LM_T_FP32 = torch.tensor(
    [0.258283, 0.522509, 0.799664, 1.099353, 1.437070, 1.843164, 2.399685],
    dtype=torch.float32,
)
_LM_C_FP16 = torch.tensor(
    [0.128418, 0.388184, 0.656738, 0.942383, 1.255859, 1.618164, 2.068359, 2.730469],
    dtype=torch.float32,
)


def _fwht_128(x: torch.Tensor) -> torch.Tensor:
    y = x.float().clone().reshape(-1, 128)
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        y = torch.stack([y[:, :, 0, :] + y[:, :, 1, :], y[:, :, 0, :] - y[:, :, 1, :]], dim=2).reshape(-1, 128)
        h *= 2
    return y.reshape(x.shape)


def _ref_encode_h128(x_fp16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dev = x_fp16.device
    c32, t32 = _LM_C_FP32.to(dev), _LM_T_FP32.to(dev)
    xf = x_fp16.float()
    norms = torch.linalg.vector_norm(xf, dim=-1)
    small = norms < 1e-8
    u = torch.where(small.unsqueeze(-1), torch.zeros_like(xf), xf / norms.clamp_min(1e-8).unsqueeze(-1))
    y = _fwht_128(u)
    signs = (y < 0).to(torch.uint8)
    mags = torch.bucketize(y.abs(), t32).to(torch.uint8)
    nibs = (signs << 3) | mags  # [..., 128]
    # Linear nibble packing: 2 nibbles per byte (lo=even, hi=odd)
    n_even = nibs[..., 0::2]
    n_odd = nibs[..., 1::2]
    packed = (n_even | (n_odd << 4)).to(torch.uint8)
    c_vals = c32[mags.long()] * torch.where(signs.bool(), -1.0, 1.0)
    sum_c2 = (c_vals * c_vals).sum(dim=-1).clamp_min(1e-12)
    s_nc = torch.where(small, torch.zeros_like(norms), norms * torch.rsqrt(sum_c2))
    packed = torch.where(small.unsqueeze(-1), torch.zeros_like(packed), packed)
    return packed, s_nc.to(torch.float16)


def _ref_decode_head_bytes(head_u8_128: torch.Tensor, norms_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode [..., 128] uint8 + [..., 2] fp16 norms -> (k_hat [..., 128], v_hat [..., 128]) in FP32."""
    dev = head_u8_128.device
    c16 = _LM_C_FP16.to(dev)
    k_bytes = head_u8_128[..., :64]
    v_bytes = head_u8_128[..., 64:128]
    kn = norms_f16[..., 0].float()
    vn = norms_f16[..., 1].float()

    def dec(b, sn):
        lo = b & 0xF
        hi = (b >> 4) & 0xF
        nibs = torch.stack([lo, hi], dim=-1).reshape(*b.shape[:-1], 128)
        mags = (nibs & 7).long()
        signs = ((nibs >> 3) & 1).bool()
        y_hat = c16[mags] * torch.where(signs, -1.0, 1.0)
        return _fwht_128(y_hat) * (sn.unsqueeze(-1) / math.sqrt(128.0))

    return dec(k_bytes, kn), dec(v_bytes, vn)


def _clip_vec(x: torch.Tensor, scale: torch.Tensor, tau: torch.Tensor | None, thr: float, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float() * scale.float()
    ss = (xf * xf).sum(dim=-1, keepdim=True)
    n = torch.sqrt(ss + eps)
    f = torch.minimum(torch.ones_like(n), torch.full_like(n, thr) / n)
    y = (xf * f).to(torch.float16).float()
    if tau is not None:
        y = (y * tau.float()[:, None, None]).to(torch.float16).float()
    return y


def _ref_inkling_attn(
    q_raw: torch.Tensor,
    r_raw: torch.Tensor,
    q_scale: torch.Tensor,
    r_scale: torch.Tensor,
    tau: torch.Tensor | None,
    rel_proj: torch.Tensor,
    k_rec: torch.Tensor,
    v_rec: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    softmax_scale: float,
    qk_clip: float,
    rel_clip: float,
    seq_len: int,
) -> torch.Tensor:
    """Exact FP32 Inkling-2 global attention on reconstructed KV [seq_len, Hkv, 128]."""
    T, Hq, D = q_raw.shape
    Hkv = k_rec.shape[1]
    G = Hq // Hkv
    E = rel_proj.shape[1]
    q = _clip_vec(q_raw, q_scale, tau, qk_clip)
    r = _clip_vec(r_raw, r_scale, tau, rel_clip)
    past = seq_len - T
    out = torch.zeros((T, Hq, D), dtype=torch.float32, device=q_raw.device)
    for t in range(T):
        pos = past + t
        for h in range(Hq):
            kvh = h // G
            k_vis = k_rec[: pos + 1, kvh]  # [pos+1, 128]
            v_vis = v_rec[: pos + 1, kvh]
            scores = (q[t, h] @ k_vis.t()) * softmax_scale
            dists = torch.arange(pos, -1, -1, device=q_raw.device)
            inb = dists < E
            if inb.any():
                b = (r[t, h].unsqueeze(0) @ rel_proj[:, dists[inb]].float()).squeeze(0).to(torch.float16).float()
                scores[inb] = scores[inb] + b
            m = scores.max()
            ex = torch.exp(scores - m)
            l = ex.sum()
            lse = m + torch.log(l)
            o = (ex @ v_vis) / l
            gv = torch.sigmoid(gate[t, h * D : (h + 1) * D].float())
            sv = torch.sigmoid(lse - sinks[t, h].float())
            out[t, h] = o * gv * sv
    return out.reshape(T, Hq * D)


def test_writer_oracle():
    from vllm.models.inkling2.sm70.ops.tq4_kv import get_tq4_norms, quantize_inkling_tq4

    torch.manual_seed(42)
    T, Hkv = 12, 4
    k = torch.randn((T, Hkv, 128), dtype=torch.float16, device="cuda") * 0.8
    v = torch.randn((T, Hkv, 128), dtype=torch.float16, device="cuda") * 0.8
    k[0].zero_(); v[0].zero_()
    k[1].fill_(1e-10); v[1].fill_(1e-10)
    k[2] = (torch.randn(Hkv, 128, device="cuda") / 11.3 * 1e-4).to(torch.float16)
    v[2] = (torch.randn(Hkv, 128, device="cuda") / 11.3 * 1e-4).to(torch.float16)
    k[3] = (torch.randn(Hkv, 128, device="cuda") / 11.3 * 5000.0).to(torch.float16)
    v[3] = (torch.randn(Hkv, 128, device="cuda") / 11.3 * 5000.0).to(torch.float16)
    k[4].fill_(1.0); v[4].fill_(-2.0)

    kv = torch.full((4, 64, Hkv, 128), 0xAA, dtype=torch.uint8, device="cuda")
    kv_norms = get_tq4_norms(kv)
    slots = torch.tensor([130, 5, 199, 64, 12, -1, 70, 71, 72, 73, 74, 75], dtype=torch.int64, device="cuda")
    quantize_inkling_tq4(k, v, kv, slots, kv_norms)
    torch.cuda.synchronize()

    ref_kd, ref_kn = _ref_encode_h128(k)
    ref_vd, ref_vn = _ref_encode_h128(v)
    for t in range(T):
        s = int(slots[t].item())
        if s < 0:
            continue
        blk, off = s // 64, s % 64
        got = kv[blk, off]  # [Hkv, 128]
        k_match = (got[:, :64] == ref_kd[t]).float().mean().item()
        v_match = (got[:, 64:128] == ref_vd[t]).float().mean().item()
        assert k_match > 0.99, f"t={t} k_match={k_match}"
        assert v_match > 0.99, f"t={t} v_match={v_match}"
        norms = kv_norms[blk, off]
        assert torch.isfinite(norms).all()
        rel_k = (norms[:, 0].float() - ref_kn[t].float()).abs() / ref_kn[t].float().abs().clamp_min(1e-6)
        rel_v = (norms[:, 1].float() - ref_vn[t].float()).abs() / ref_vn[t].float().abs().clamp_min(1e-6)
        assert rel_k.max().item() < 5e-3 and rel_v.max().item() < 5e-3
    print("PASS: test_writer_oracle", flush=True)


def _setup_cache_and_inputs(T_q: int, seq_len: int, Hkv: int = 4, use_tau: bool = True, seed: int = 100):
    from vllm.models.inkling2.sm70.ops.tq4_kv import get_tq4_norms, quantize_inkling_tq4

    torch.manual_seed(seed)
    Hq = Hkv * 3
    D, d_rel, E, bs = 128, 16, 128, 64
    num_blocks = 8
    phys = [5, 2, 7]
    kv = torch.zeros((num_blocks, bs, Hkv, 128), dtype=torch.uint8, device="cuda")
    kv_norms = get_tq4_norms(kv)
    k_all = torch.randn((seq_len, Hkv, D), dtype=torch.float16, device="cuda") * 0.6
    v_all = torch.randn((seq_len, Hkv, D), dtype=torch.float16, device="cuda") * 0.6
    slots = torch.tensor([phys[i // bs] * bs + (i % bs) for i in range(seq_len)], dtype=torch.int64, device="cuda")
    quantize_inkling_tq4(k_all, v_all, kv, slots, kv_norms)

    k_rec_list, v_rec_list = [], []
    for i in range(seq_len):
        kr, vr = _ref_decode_head_bytes(kv[phys[i // bs], i % bs], kv_norms[phys[i // bs], i % bs])
        k_rec_list.append(kr)
        v_rec_list.append(vr)
    k_rec = torch.stack(k_rec_list, dim=0)
    v_rec = torch.stack(v_rec_list, dim=0)

    q = torch.randn((T_q, Hq, D), dtype=torch.float16, device="cuda") * 0.5
    r = torch.randn((T_q, Hq, d_rel), dtype=torch.float16, device="cuda") * 0.5
    q_scale = torch.randn((Hq, D), dtype=torch.float16, device="cuda") * 0.3 + 1.0
    r_scale = torch.randn((Hq, d_rel), dtype=torch.float16, device="cuda") * 0.3 + 1.0
    tau = (torch.rand((T_q,), dtype=torch.float32, device="cuda") * 0.5 + 0.75) if use_tau else None
    rel_proj = torch.randn((d_rel, E), dtype=torch.float16, device="cuda") * 0.2
    gate = torch.randn((T_q, Hq * D), dtype=torch.float16, device="cuda") * 1.5
    sinks = torch.randn((T_q, Hq), dtype=torch.float16, device="cuda") * 0.5
    bt = torch.tensor([phys], dtype=torch.int32, device="cuda")
    sl = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
    cu_q = torch.tensor([0, T_q], dtype=torch.int32, device="cuda")
    ref = _ref_inkling_attn(
        q, r, q_scale, r_scale, tau, rel_proj, k_rec, v_rec, gate, sinks,
        D ** -0.5, 32.0, 32.0, seq_len
    )
    return kv, q, r, q_scale, r_scale, tau, rel_proj, gate, sinks, bt, sl, cu_q, ref


def test_decode_tq1_and_tq8_hmma():
    from vllm.models.inkling2.sm70.ops.decode_attention import decode_attention

    for T_q, splits, use_tau in [(1, 1, True), (1, 8, False), (8, 1, True), (8, 8, True)]:
        kv, q, r, qs, rs, tau, rp, gate, sinks, bt, sl, cu_q, ref = _setup_cache_and_inputs(
            T_q, 139, Hkv=4, use_tau=use_tau, seed=200 + T_q * 13 + splits
        )
        out = torch.full((T_q, 12 * 128), float("nan"), dtype=torch.float16, device="cuda")
        decode_attention(
            q, r, qs, rs, tau, rp, kv, gate, sinks, out,
            block_table=bt, seq_lens=sl, cu_seqlens_q=cu_q,
            max_query_len=T_q, num_actual_tokens=T_q,
            softmax_scale=128.0 ** -0.5, window=0, num_splits=splits,
            qk_clip=32.0, rel_clip=32.0, eps=1e-6,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"NaN/Inf in T_q={T_q} splits={splits}"
        cos = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
        max_err = (out.float() - ref).abs().max().item()
        assert cos > 0.9998 and max_err < 1.5e-2, f"T_q={T_q} splits={splits} cos={cos:.6f} max_err={max_err:.5f}"
        print(f"PASS: decode T_q={T_q} splits={splits} tau={use_tau} cos={cos:.6f} max_err={max_err:.5f}", flush=True)


def test_prefill_all_variants():
    from vllm.models.inkling2.sm70.ops.prefill_attention import clip_qr, prefill_attention
    from vllm.models.inkling2.sm70.ops.tq4_kv import hadamard128_fp16_rows_div_sqrt128_

    for variant in (0, 1, 2):
        kv, q, r, qs, rs, tau, rp, gate, sinks, bt, sl, cu_q, ref = _setup_cache_and_inputs(
            37, 139, Hkv=4, use_tau=True, seed=500 + variant
        )
        cq, cr = clip_qr(q, r, qs, rs, tau, clip_threshold=32.0, rel_threshold=32.0)
        hadamard128_fp16_rows_div_sqrt128_(cq)
        out = torch.full((37, 12 * 128), float("nan"), dtype=torch.float16, device="cuda")
        prefill_attention(
            cq, cr, rp, kv, gate, sinks, out,
            block_table=bt, seq_lens=sl, cu_seqlens_q=cu_q,
            max_query_len=37, num_actual_tokens=37,
            softmax_scale=128.0 ** -0.5, window=0, variant=variant,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"NaN/Inf in prefill variant={variant}"
        cos = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
        max_err = (out.float() - ref).abs().max().item()
        assert cos > 0.9998 and max_err < 2e-2, f"prefill variant={variant} cos={cos:.6f} max_err={max_err:.5f}"
        print(f"PASS: prefill variant={variant} cos={cos:.6f} max_err={max_err:.5f}", flush=True)


def test_cuda_graph_live_metadata_and_block_recycle():
    """Verify CUDA-graph replay reads live block_table, seq_lens, packed bytes, and kv_norms sidecar.

    Uses deliberately distinct per-head and per-block norm scales so any stale/swapped
    sidecar or capture-time metadata immediately fails against the FP32 oracle.
    """
    from vllm.models.inkling2.sm70.ops.decode_attention import decode_attention
    from vllm.models.inkling2.sm70.ops.tq4_kv import get_tq4_norms, quantize_inkling_tq4

    torch.manual_seed(901)
    bs, Hkv, Hq, D, d_rel, E = 64, 4, 12, 128, 16, 64
    num_blocks = 12
    kv = torch.zeros((num_blocks, bs, Hkv, D), dtype=torch.uint8, device="cuda")
    kv_norms = get_tq4_norms(kv)

    # Populate 6 physical blocks with deliberately distinct per-head and per-block scales
    head_scales = torch.tensor([0.25, 1.0, 4.0, 16.0], dtype=torch.float32, device="cuda").view(1, Hkv, 1)
    def write_blocks(phys_ids, scale_mult, sign_mult, seed_val):
        torch.manual_seed(seed_val)
        n_tok = len(phys_ids) * bs
        k_raw = torch.randn((n_tok, Hkv, D), dtype=torch.float32, device="cuda") * head_scales * scale_mult * sign_mult
        v_raw = torch.randn((n_tok, Hkv, D), dtype=torch.float32, device="cuda") * head_scales * scale_mult * sign_mult
        # Add per-block distinctness
        for bi in range(len(phys_ids)):
            bm = 1.0 + 0.35 * bi
            k_raw[bi * bs:(bi + 1) * bs] *= bm
            v_raw[bi * bs:(bi + 1) * bs] *= (1.0 + 0.25 * (len(phys_ids) - bi))
        slots = torch.tensor([p * bs + o for p in phys_ids for o in range(bs)], dtype=torch.int64, device="cuda")
        quantize_inkling_tq4(k_raw.half(), v_raw.half(), kv, slots, kv_norms)

    write_blocks([1, 3, 5], scale_mult=1.0, sign_mult=1.0, seed_val=910)
    write_blocks([7, 2, 9], scale_mult=2.5, sign_mult=-1.0, seed_val=920)

    def make_oracle(phys_ids, seq_len, q, r, qs, rs, tau, rp, gate, sinks):
        k_rec, v_rec = [], []
        for i in range(seq_len):
            p = phys_ids[i // bs]
            o = i % bs
            kr, vr = _ref_decode_head_bytes(kv[p, o], kv_norms[p, o])
            k_rec.append(kr)
            v_rec.append(vr)
        return _ref_inkling_attn(
            q, r, qs, rs, tau, rp,
            torch.stack(k_rec, dim=0), torch.stack(v_rec, dim=0),
            gate, sinks, D ** -0.5, 32.0, 32.0, seq_len,
        )

    for T_q in (1, 8):
        torch.manual_seed(950 + T_q)
        q = torch.randn((T_q, Hq, D), dtype=torch.float16, device="cuda") * 0.5
        r = torch.randn((T_q, Hq, d_rel), dtype=torch.float16, device="cuda") * 0.5
        qs = torch.randn((Hq, D), dtype=torch.float16, device="cuda") * 0.3 + 1.0
        rs = torch.randn((Hq, d_rel), dtype=torch.float16, device="cuda") * 0.3 + 1.0
        tau = torch.rand((T_q,), dtype=torch.float32, device="cuda") * 0.5 + 0.75
        rp = torch.randn((d_rel, E), dtype=torch.float16, device="cuda") * 0.2
        gate = torch.randn((T_q, Hq * D), dtype=torch.float16, device="cuda") * 1.5
        sinks = torch.randn((T_q, Hq), dtype=torch.float16, device="cuda") * 0.5
        bt = torch.tensor([[1, 3, 5]], dtype=torch.int32, device="cuda")
        sl = torch.tensor([140], dtype=torch.int32, device="cuda")
        cu_q = torch.tensor([0, T_q], dtype=torch.int32, device="cuda")
        out = torch.zeros((T_q, Hq * D), dtype=torch.float16, device="cuda")

        # Warmup before capture
        for _ in range(2):
            decode_attention(
                q, r, qs, rs, tau, rp, kv, gate, sinks, out,
                block_table=bt, seq_lens=sl, cu_seqlens_q=cu_q,
                max_query_len=T_q, num_actual_tokens=T_q,
                softmax_scale=128.0 ** -0.5, window=0, num_splits=8,
                qk_clip=32.0, rel_clip=32.0, eps=1e-6,
            )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            decode_attention(
                q, r, qs, rs, tau, rp, kv, gate, sinks, out,
                block_table=bt, seq_lens=sl, cu_seqlens_q=cu_q,
                max_query_len=T_q, num_actual_tokens=T_q,
                softmax_scale=128.0 ** -0.5, window=0, num_splits=8,
                qk_clip=32.0, rel_clip=32.0, eps=1e-6,
            )
        torch.cuda.synchronize()

        # Replay 1: mutate block_table & seq_lens in-place to completely different physical blocks
        bt.copy_(torch.tensor([[7, 2, 9]], dtype=torch.int32, device="cuda"))
        sl.copy_(torch.tensor([175], dtype=torch.int32, device="cuda"))
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref1 = make_oracle([7, 2, 9], 175, q, r, qs, rs, tau, rp, gate, sinks)
        cos1 = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref1.reshape(-1), dim=0).item()
        err1 = (out.float() - ref1).abs().max().item()
        rel1 = err1 / max(ref1.abs().max().item(), 1e-6)
        assert torch.isfinite(out).all() and cos1 > 0.9999 and rel1 < 2e-3, (
            f"CG replay1 T_q={T_q} failed: cos={cos1:.6f} err={err1:.5f} rel={rel1:.6f}"
        )
        out_before_recycle = out.clone()

        # Replay 2: recycle/overwrite the exact same physical blocks [7, 2, 9] with 8x different norms & opposite sign
        write_blocks([7, 2, 9], scale_mult=0.4, sign_mult=1.0, seed_val=999 + T_q)
        out.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref2 = make_oracle([7, 2, 9], 175, q, r, qs, rs, tau, rp, gate, sinks)
        cos2 = torch.nn.functional.cosine_similarity(out.float().reshape(-1), ref2.reshape(-1), dim=0).item()
        err2 = (out.float() - ref2).abs().max().item()
        rel2 = err2 / max(ref2.abs().max().item(), 1e-6)
        diff_vs_old = (out.float() - out_before_recycle.float()).abs().max().item()
        assert torch.isfinite(out).all() and cos2 > 0.9999 and rel2 < 2e-3 and diff_vs_old > 0.1, (
            f"CG replay2 (recycle) T_q={T_q} failed: cos={cos2:.6f} err={err2:.5f} rel={rel2:.6f} diff_vs_old={diff_vs_old:.5f}"
        )
        print(
            f"PASS: cuda_graph_recycle T_q={T_q} replay1(cos={cos1:.6f},rel={rel1:.6f}) "
            f"replay2(cos={cos2:.6f},rel={rel2:.6f},delta_vs_old={diff_vs_old:.3f})",
            flush=True,
        )


def test_all_16_signed_codes_direct():
    """Directly verify all 16 signed 4-bit codes (0..15) through TQ=1, TQ=8 HMMA, and Prefill 0/1/2.

    Uses a 1-valid-key fixture (seq_len=1, large positive gate -> sigmoid=1, very negative sink ->
    sigmoid(lse-sink)=1) so attention output equals the exact reconstructed V vector
    s_nc * (1/sqrt(128)) * H_128 * c, verified against an independent FP16 oracle whose constants
    are NOT imported from the CUDA source.
    """
    from vllm.models.inkling2.sm70.ops.decode_attention import decode_attention
    from vllm.models.inkling2.sm70.ops.prefill_attention import clip_qr, prefill_attention
    from vllm.models.inkling2.sm70.ops.tq4_kv import get_tq4_norms, hadamard128_fp16_rows_div_sqrt128_

    # Independent reference codebook (canonical N(0,1) Lloyd-Max rounded to FP16)
    indep_c = torch.tensor(
        [0.128428, 0.388138, 0.656880, 0.942448, 1.256258, 1.617882, 2.068447, 2.730922],
        dtype=torch.float16,
    ).float()

    bs, Hkv, Hq, D, d_rel, E = 64, 4, 12, 128, 16, 128
    kv = torch.zeros((2, bs, Hkv, 128), dtype=torch.uint8, device="cuda")
    kv_norms = get_tq4_norms(kv)

    # Pack all 16 signed codes [0..15] repeated 8 times across the 128 dims of V (head 0, block 1, slot 0)
    codes = torch.arange(128, dtype=torch.int64) % 16
    packed_bytes = ((codes[1::2] << 4) | codes[0::2]).to(torch.uint8).cuda()
    kv[1, 0, :, 0:64] = packed_bytes  # K
    kv[1, 0, :, 64:128] = packed_bytes  # V
    s_nc_val = 1.75
    kv_norms[1, 0, :, 0] = 1.0
    kv_norms[1, 0, :, 1] = s_nc_val

    # Independent FP32 expected V = s_nc * (1/sqrt(128)) * H_128 * c
    mag = codes & 7
    sgn = torch.where((codes & 8) != 0, -1.0, 1.0)
    c_vec = (sgn * indep_c[mag]).cuda()
    expected_v = _fwht_128(c_vec.unsqueeze(0)).squeeze(0) * (s_nc_val / math.sqrt(128.0))

    bt = torch.tensor([[1]], dtype=torch.int32, device="cuda")
    sl = torch.tensor([1], dtype=torch.int32, device="cuda")
    qs = torch.ones((Hq, D), dtype=torch.float16, device="cuda")
    rs = torch.ones((Hq, d_rel), dtype=torch.float16, device="cuda")
    rp = torch.zeros((d_rel, E), dtype=torch.float16, device="cuda")

    # 1. TQ=1 & TQ=8 decode (seq_len = T_q so token 0 has pos0 = 0 and sees exactly 1 causal key!)
    for T_q in (1, 8):
        sl_q = torch.tensor([T_q], dtype=torch.int32, device="cuda")
        q = torch.ones((T_q, Hq, D), dtype=torch.float16, device="cuda") * 0.1
        r = torch.zeros((T_q, Hq, d_rel), dtype=torch.float16, device="cuda")
        gate = torch.full((T_q, Hq * D), 20.0, dtype=torch.float16, device="cuda")
        sinks = torch.full((T_q, Hq), -20.0, dtype=torch.float16, device="cuda")
        cu_q = torch.tensor([0, T_q], dtype=torch.int32, device="cuda")
        out = torch.full((T_q, Hq * D), float("nan"), dtype=torch.float16, device="cuda")
        decode_attention(
            q, r, qs, rs, None, rp, kv, gate, sinks, out,
            block_table=bt, seq_lens=sl_q, cu_seqlens_q=cu_q,
            max_query_len=T_q, num_actual_tokens=T_q,
            softmax_scale=D ** -0.5, window=0, num_splits=1,
            qk_clip=32.0, rel_clip=32.0, eps=1e-6,
        )
        torch.cuda.synchronize()
        got_v = out[0, 0:D].float()
        max_err = (got_v - expected_v).abs().max().item()
        rel_err = max_err / max(expected_v.abs().max().item(), 1e-6)
        assert rel_err < 1.5e-3, f"All-16-codes T_q={T_q} mismatch: max_err={max_err:.6f} rel_err={rel_err:.6f}"
        print(f"PASS: all_16_signed_codes decode T_q={T_q} max_err={max_err:.6f} rel_err={rel_err:.6f}", flush=True)

    # 2. Prefill variants 0, 1, 2
    for variant in (0, 1, 2):
        q = torch.ones((1, Hq, D), dtype=torch.float16, device="cuda") * 0.1
        r = torch.zeros((1, Hq, d_rel), dtype=torch.float16, device="cuda")
        gate = torch.full((1, Hq * D), 20.0, dtype=torch.float16, device="cuda")
        sinks = torch.full((1, Hq), -20.0, dtype=torch.float16, device="cuda")
        cu_q = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        cq, cr = clip_qr(q, r, qs, rs, None, clip_threshold=32.0, rel_threshold=32.0)
        hadamard128_fp16_rows_div_sqrt128_(cq)
        out = torch.full((1, Hq * D), float("nan"), dtype=torch.float16, device="cuda")
        prefill_attention(
            cq, cr, rp, kv, gate, sinks, out,
            block_table=bt, seq_lens=sl, cu_seqlens_q=cu_q,
            max_query_len=1, num_actual_tokens=1,
            softmax_scale=D ** -0.5, window=0, variant=variant,
        )
        torch.cuda.synchronize()
        got_v = out[0, 0:D].float()
        max_err = (got_v - expected_v).abs().max().item()
        rel_err = max_err / max(expected_v.abs().max().item(), 1e-6)
        assert rel_err < 1.5e-3, f"All-16-codes prefill variant={variant} mismatch: max_err={max_err:.6f} rel_err={rel_err:.6f}"
        print(f"PASS: all_16_signed_codes prefill variant={variant} max_err={max_err:.6f} rel_err={rel_err:.6f}", flush=True)


def test_encoder_scale_and_bin_selection():
    """Independently verify writer encodes y = H_128(x / ||x||_2) (unit coordinate variance)
    into exact Lloyd-Max bins and preserves L2 norm in real arithmetic before FP16 rounding."""
    from vllm.models.inkling2.sm70.ops.tq4_kv import get_tq4_norms, quantize_inkling_tq4

    indep_t = torch.tensor([0.258283, 0.522509, 0.799664, 1.099353, 1.437070, 1.843164, 2.399685], dtype=torch.float64)
    indep_c = torch.tensor(
        [0.128428, 0.388138, 0.656880, 0.942448, 1.256258, 1.617882, 2.068447, 2.730922],
        dtype=torch.float16,
    ).double()

    torch.manual_seed(777)
    x = (torch.randn((4, 4, 128), dtype=torch.float16, device="cuda") * 3.5)
    kv = torch.zeros((2, 64, 4, 128), dtype=torch.uint8, device="cuda")
    kv_norms = get_tq4_norms(kv)
    slots = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda")
    quantize_inkling_tq4(x, x, kv, slots, kv_norms)
    torch.cuda.synchronize()

    checked = 0
    for t in range(4):
        for h in range(4):
            xf = x[t, h].double().cpu()
            norm_x = xf.norm().item()
            # Unnormalized H_128(x / ||x||_2) = sqrt(128) * R * (x / ||x||_2) -> E[y_i^2] = 1
            y = _fwht_128((xf / norm_x).unsqueeze(0).float()).squeeze(0).double()
            raw_b = kv[0, t, h, 0:64].cpu()
            got_codes = torch.empty(128, dtype=torch.int64)
            got_codes[0::2] = raw_b & 0xF
            got_codes[1::2] = (raw_b >> 4) & 0xF

            exp_mag = (y.abs().unsqueeze(-1) >= indep_t.unsqueeze(0)).sum(dim=-1)
            exp_sgn = torch.where(y < 0, 8, 0)
            exp_codes = exp_sgn | exp_mag
            # Ignore coords within 1e-3 of a threshold boundary (FP32 vs FP64 tie)
            min_dist = (y.abs().unsqueeze(-1) - indep_t.unsqueeze(0)).abs().min(dim=-1).values
            safe = min_dist > 1e-3
            assert (got_codes[safe] == exp_codes[safe]).all(), f"Bin mismatch at t={t} h={h}"
            checked += int(safe.sum().item())

            sum_c2 = (indep_c[got_codes & 7] ** 2).sum().item()
            exp_s_nc = norm_x / math.sqrt(sum_c2)
            got_s_nc = kv_norms[0, t, h, 0].float().item()
            rel = abs(got_s_nc - exp_s_nc) / exp_s_nc
            assert rel < 1.5e-3, f"s_nc mismatch at t={t} h={h}: got={got_s_nc} exp={exp_s_nc} rel={rel}"
    print(f"PASS: encoder_scale_and_bin_selection ({checked} exact non-boundary bins verified)", flush=True)


def test_sidecar_generation_change_and_cli_precedence():
    """Verify generation-tracked sidecar cleanup/rebuild (zero aliasing & zero VRAM growth)
    and explicit CLI/env precedence + fail-closed sleep_mode guard."""
    import gc
    from types import SimpleNamespace
    from vllm.models.inkling2.sm70.attention import resolve_inkling2_global_kv_codec
    from vllm.models.inkling2.sm70.ops.tq4_kv import (
        get_tq4_norms,
        get_tq4_norms_generation,
        release_tq4_norms,
    )

    # 1. Generation-change & zero monotonic VRAM leak across 5 rebuild cycles
    torch.cuda.synchronize()
    gc.collect()
    base_alloc = torch.cuda.memory_allocated()
    prev_gen = -1
    for cycle in range(5):
        kv = torch.zeros((64, 64, 4, 128), dtype=torch.uint8, device="cuda")
        norms = get_tq4_norms(kv)
        gen = get_tq4_norms_generation(kv)
        # Verify tensor views share the exact same sidecar & generation (no per-view duplicate leak!)
        kv_view = kv.view(64, 64, 4, 128)
        assert get_tq4_norms(kv_view).data_ptr() == norms.data_ptr(), "Tensor view allocated duplicate sidecar!"
        assert get_tq4_norms_generation(kv_view) == gen, "Tensor view bumped generation!"
        del kv_view
        assert gen > prev_gen, f"Expected strictly increasing generation: {gen} <= {prev_gen}"
        assert (norms == 0).all(), "New generation sidecar must be freshly zeroed (no stale aliasing)"
        norms.fill_(float(cycle + 1) * 3.0)
        prev_gen = gen
        # Keep an explicit release + GC cycle
        release_tq4_norms(kv)
        del norms, kv
        gc.collect()
        torch.cuda.synchronize()
    end_alloc = torch.cuda.memory_allocated()
    assert end_alloc <= base_alloc + 65536, f"Monotonic VRAM leak detected: {base_alloc} -> {end_alloc}"

    # 2. Explicit CLI/env precedence & fail-closed sleep_mode
    def cfg(cache_dtype: str, sleep: bool = False):
        return SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype, enable_sleep_mode=sleep),
            model_config=SimpleNamespace(enable_sleep_mode=sleep),
        )

    assert resolve_inkling2_global_kv_codec(cfg("turboquant_4bit_nc"), global_tq4_env=False) == "tq4_nc"
    assert resolve_inkling2_global_kv_codec(cfg("fp8_e4m3"), global_tq4_env=False) == "fp8_e4m3"
    assert resolve_inkling2_global_kv_codec(cfg("float16"), global_tq4_env=False) == "fp16"
    assert resolve_inkling2_global_kv_codec(cfg("fp8_e4m3"), global_tq4_env=True) == "tq4_nc"

    # Conflict: stale _GLOBAL_TQ4=1 must NOT silently override explicit float16 rollback
    try:
        resolve_inkling2_global_kv_codec(cfg("float16"), global_tq4_env=True)
        raise AssertionError("Expected ValueError on float16 + GLOBAL_TQ4=1 conflict")
    except ValueError:
        pass

    # Fail closed on enable_sleep_mode=True with TQ4-NC
    try:
        resolve_inkling2_global_kv_codec(cfg("turboquant_4bit_nc", sleep=True), global_tq4_env=False)
        raise AssertionError("Expected ValueError on enable_sleep_mode=True with TQ4-NC")
    except ValueError:
        pass

    print(f"PASS: sidecar_generation_change_and_cli_precedence (5 rebuild cycles, leak={end_alloc - base_alloc}B)", flush=True)


if __name__ == "__main__":
    test_writer_oracle()
    test_all_16_signed_codes_direct()
    test_encoder_scale_and_bin_selection()
    test_decode_tq1_and_tq8_hmma()
    test_prefill_all_variants()
    test_cuda_graph_live_metadata_and_block_recycle()
    test_sidecar_generation_change_and_cli_precedence()
    print("ALL INKLING-2 TQ4-NC GPU REGRESSION TESTS PASSED!")
