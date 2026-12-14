# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for SlidingWindowManager reuse_first LRU protection."""

from types import SimpleNamespace

from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import SlidingWindowSpec


def _make_manager(num_gpu_blocks: int, sliding_window: int = 4096):
    fn = get_hash_fn_by_name("sha256")
    init_none_hash(fn)
    spec = SlidingWindowSpec(
        block_size=32,
        num_kv_heads=1,
        head_size=128,
        dtype=None,
        sliding_window=sliding_window,
    )
    pool = BlockPool(
        num_gpu_blocks=num_gpu_blocks,
        enable_caching=True,
        hash_block_size=32,
    )
    mgr = SlidingWindowManager(
        kv_cache_spec=spec,
        block_pool=pool,
        kv_cache_group_id=0,
        dcp_world_size=1,
        pcp_world_size=1,
        enable_caching=True,
    )
    mgr.use_eagle = True
    mgr.alignment_tokens = 32
    hasher = get_request_block_hasher(32, fn, False)
    return spec, pool, mgr, hasher


def _make_req(hasher, rid: str, toks: list[int]):
    req = SimpleNamespace(
        request_id=rid,
        block_hashes=[],
        num_tokens=len(toks),
        num_prompt_tokens=len(toks),
        all_token_ids=toks,
        mm_features=[],
        lora_request=None,
        cache_salt=None,
        prompt_embeds=None,
    )
    req.block_hashes = hasher(req)
    return req


def test_swa_reuse_first_preserves_sibling_replay_window_with_headroom():
    """Extending a cached prefix must not prepend prior cached SWA blocks to
    the head of the free queue when ample pool headroom exists."""
    spec, pool, mgr, hasher = _make_manager(num_gpu_blocks=4000)

    shared = list(range(8000))
    # 1. Prime shared prefix + 64 tokens.
    r1 = _make_req(hasher, "prime", shared + list(range(100_000, 100_064)))
    mgr.allocate_new_blocks("prime", r1.num_tokens, r1.num_tokens)
    mgr.cache_blocks(r1, r1.num_tokens)
    mgr.remove_skipped_blocks("prime", r1.num_tokens, r1.num_prompt_tokens)
    mgr.free("prime")

    # 2. Follow-up extends past prime, moving the SWA window forward.
    r2 = _make_req(
        hasher,
        "code_sel",
        shared + list(range(100_000, 100_064)) + list(range(200_000, 200_256)),
    )
    hit2 = mgr.find_longest_cache_hit(
        r2.block_hashes, r2.num_tokens - 1, [0], pool, spec, True, 32
    )[0]
    assert len(hit2) * 32 == 8032
    mgr.allocate_new_computed_blocks("code_sel", hit2, len(hit2) * 32, 0)
    mgr.allocate_new_blocks("code_sel", r2.num_tokens, r2.num_tokens)
    mgr.cache_blocks(r2, r2.num_tokens)
    mgr.remove_skipped_blocks("code_sel", r2.num_tokens, r2.num_prompt_tokens)

    # Allocate a small unrelated request that would immediately cannibalize
    # reuse_first=True blocks at the head of free_block_queue.
    r_tmp = _make_req(hasher, "tmp", list(range(500_000, 500_512)))
    mgr.allocate_new_blocks("tmp", r_tmp.num_tokens, r_tmp.num_tokens)
    mgr.free("code_sel")
    mgr.free("tmp")

    # 3. Sibling branch sharing `shared` must still hit the full 7,968-tok
    # aligned prefix (before fix this collapsed to 3,296 tok or 0 at 240K/887K).
    r3 = _make_req(hasher, "code_hold", shared + list(range(300_000, 300_128)))
    hit3 = mgr.find_longest_cache_hit(
        r3.block_hashes, r3.num_tokens - 1, [0], pool, spec, True, 32
    )[0]
    assert len(hit3) * 32 == 7968


def test_swa_reuse_first_still_recycles_under_low_memory_pressure():
    """When free blocks fall at or below the headroom floor (<= 256 / 10%),
    reuse_first=True remains active so expired blocks are recycled first."""
    spec, pool, mgr, hasher = _make_manager(num_gpu_blocks=300, sliding_window=128)

    toks = list(range(8000))
    r1 = _make_req(hasher, "tight", toks)
    mgr.allocate_new_blocks("tight", r1.num_tokens, r1.num_tokens)
    mgr.cache_blocks(r1, r1.num_tokens)
    # Free blocks left < 256, so protect_cached_lru is False and expired
    # blocks are prepended to free_block_queue for immediate reuse.
    assert pool.get_num_free_blocks() <= max(256, pool.num_gpu_blocks // 10)
    before_free = pool.get_num_free_blocks()
    mgr.remove_skipped_blocks("tight", r1.num_tokens, r1.num_prompt_tokens)
    assert pool.get_num_free_blocks() > before_free
    mgr.free("tight")
