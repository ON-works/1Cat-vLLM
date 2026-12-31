// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared QSA union-prefill / sparse-decode eligibility predicates and fallback wrappers.

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::{DevicePtr, OnecatKvCodec, OnecatQsaSparseAttnDesc, OnecatStream, Session};

#[inline]
pub(super) const fn qsa_kv_supports_union_prefill(c: OnecatKvCodec) -> bool {
    matches!(
        c,
        OnecatKvCodec::ONECAT_KV_FP16
            | OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
            | OnecatKvCodec::ONECAT_KV_FP8_E4M3
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) const fn qsa_union_sparse_decode_ok(
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    head_dim: i32,
    block_size: i32,
    kv_codec: OnecatKvCodec,
    local_q_heads: i32,
    local_kv_heads: i32,
    topk_num_pages: i32,
) -> bool {
    num_seqs > 0
        && num_tokens > 0
        && max_q_len >= 1
        && max_q_len <= 8
        && head_dim == 256
        && block_size == 16
        && qsa_kv_supports_union_prefill(kv_codec)
        && local_kv_heads > 0
        && (local_q_heads % (local_kv_heads * 4)) == 0
        && topk_num_pages > 0
        && topk_num_pages <= 192
}

pub(super) fn run_qsa_union_or_fallback(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    gate_ptr: DevicePtr,
    kv_is_unscaled: bool,
    stream: OnecatStream,
) -> Result<bool> {
    match ops_attn::qsa_sparse_prefill_union_d256_fp16(sess, desc, gate_ptr, stream) {
        Ok(()) => Ok(true),
        Err(_) if !kv_is_unscaled => {
            ops_attn::qsa_sparse_attention(sess, desc, stream)?;
            Ok(false)
        }
        Err(e) => Err(e),
    }
}

pub(super) fn run_qsa_sparse_decode_or_fallback(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    gate_ptr: DevicePtr,
    kv_is_unscaled: bool,
    stream: OnecatStream,
) -> Result<bool> {
    match ops_attn::qsa_sparse_decode_gated(sess, desc, gate_ptr, 0, stream) {
        Ok(()) => Ok(true),
        Err(_) if !kv_is_unscaled => {
            ops_attn::qsa_sparse_attention(sess, desc, stream)?;
            Ok(false)
        }
        Err(e) => Err(e),
    }
}
