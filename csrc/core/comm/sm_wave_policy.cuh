// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.1.0 — Shared Dynamic SM Wave-Alignment Policy Helper.
// Single source of truth replacing hardcoded 80/160/240/320 SM literals so
// persistent and split-K kernels align cleanly to 72-SM (PG503-216), 80-SM
// (SXM2/PCIe), and CUDA Green Context SM partitions alike.
// STRICT HYGIENE: Zero Torch / Python / getenv. Fail-closed SM query.
#pragma once

#include "comm/nvlink_comm_common.cuh"

#include <algorithm>
#include <cstdint>

namespace onecat::comm {

// Fail-closed query of hardware SM count visible to `stream` on `device_id`.
inline OnecatStatus query_active_stream_sms(int32_t device_id,
                                            OnecatStream stream,
                                            int32_t* out_sms) {
  if (out_sms == nullptr) {
    onecat::detail::set_last_error("query_active_stream_sms: null out_sms");
    return ONECAT_ERR_INVALID_ARG;
  }
  int32_t sms = 0;
  const OnecatStatus st = query_onecat_stream_sm_count(device_id, stream, &sms);
  if (st != ONECAT_OK) {
    return st;
  }
  if (sms <= 0) {
    onecat::detail::set_last_error(
        "query_active_stream_sms: nonpositive stream SM count");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_sms = sms;
  return ONECAT_OK;
}

// Separates static scratch-buffer capacity (`max_capacity`) from active
// persistent launch width (`blocks_per_sm * stream_sms`).
inline int32_t persistent_wave_grid_x(int32_t stream_sms,
                                      int32_t blocks_per_sm,
                                      int32_t max_capacity,
                                      int32_t max_work_tiles) {
  const int32_t sms = std::max<int32_t>(1, stream_sms);
  const int32_t target = sms * std::max<int32_t>(1, blocks_per_sm);
  const int32_t cap = std::max<int32_t>(1, max_capacity);
  const int32_t work = std::max<int32_t>(1, max_work_tiles);
  return std::min<int32_t>(target, std::min<int32_t>(cap, work));
}

// Computes split-K factor targeting `target_waves` full SM waves.
inline int32_t aligned_split_count(int32_t base_ctas, int32_t stream_sms,
                                   int32_t target_waves, int32_t max_splits) {
  const int32_t target_ctas =
      std::max<int32_t>(1, stream_sms) * std::max<int32_t>(1, target_waves);
  const int32_t bc = std::max<int32_t>(1, base_ctas);
  const int32_t raw = (target_ctas + bc - 1) / bc;
  return std::max<int32_t>(1, std::min<int32_t>(max_splits, raw));
}

}  // namespace onecat::comm
