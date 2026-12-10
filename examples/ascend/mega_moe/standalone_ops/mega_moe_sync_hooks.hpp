// ProgressStage, Pull-Based Wave Dispatch, In-Kernel Wave Combine Push & Fused Epilogue Hooks
// for TileLang Mega-MoE (Stage 2 / Stage 3b / Stage 3c Single Mega-Kernel).
//
// Stage 3c Single Mega-Kernel (1 kernel launch / rank):
//   1. Pull-Based Wave Dispatch + Fused In-UB Hardware `asc_transto5hd_b16` SF Transpose:
//      - Zero cross-rank Dispatch barrier; zero HBM `sf_rm` round-trip.
//      - During Phase 1 Shared FFN (~365 us), idle AIV0 (32 cores) pulls Waves 0..aiv0_pull_waves-1
//        and idle AIV1 (during Shared Linear2) pulls Wave aiv0_pull_waves.
//      - During Phase 2 Routed Linear1 tile gaps (each AIC tile ~25 us vs AIV1 SwiGLU ~2.5 us),
//        AIV1 interleaves 16-row quarter pulls of Wave `w + pre_pull_waves` (or Combine Push of
//        Wave `w - 1` once Dispatch is done), hiding 100% of Dispatch and ~83% of Combine!
//   2. Atomic-Order Wave Handoffs (`mm_stage3c_aiv1_publish_and_comm_wave`):
//      - Publishes `kLinear1Ready` FIRST (releasing AIC immediately for Routed Linear2), then
//        finishes Wave `w + pre_pull_waves` Pull and Wave `w - 1` Combine Push strictly in parallel.
//   3. Fused Single-Kernel Phase 3 Epilogue (`mm_stage3c_epilogue_all`):
//      - All 64 AIVs (AIV0 reusing `ub_aiv0_comm` 56KB, AIV1 reusing `ub_comb_push` 80KB — ZERO
//        extra UB overhead!) push the final wave's Combine rows, run 8-card peer barrier, execute
//        2-stage double-buffered FP32 Reduce + Resident-Weight UB RMSNorm (`__simd_vf__`), and
//        self-reset `gm_progress` for the next iteration.

#include "tl_templates/ascend/dcache_bypass.h"
#include <c_api/asc_simd.h>

namespace mega_moe_hooks {

constexpr int32_t kDispatched   = 0;
constexpr int32_t kLinear1Ready = 1;
constexpr int32_t kLinear2Ready = 2;
constexpr int32_t kCombineSent  = 3;
constexpr int32_t kNumStages    = 4;
constexpr int32_t kMaxSpins     = 2000000;

__aicore__ inline void mm_backoff(uint64_t cycles = 64u) {
    const uint64_t until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

__aicore__ inline int32_t mm_coprime_stride(int32_t n, int32_t target_div) {
    if (n <= 1) {
        return 1;
    }
    int32_t s = (n + target_div - 1) / target_div;
    if (s < 1) {
        s = 1;
    }
    for (;; ++s) {
        int32_t a = s;
        int32_t b = n;
        while (b != 0) {
            int32_t rem = a % b;
            a = b;
            b = rem;
        }
        if (a == 1) {
            return s;
        }
    }
}

// ===========================================================================
// A. Per-Wave ProgressStage Primitives (Stage 2 / Stage 3b / Stage 3c)
// ===========================================================================

template <typename UbPtr>
__aicore__ inline void mm_wave_publish_aiv1(
    UbPtr ub_anchor,
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t core_id,
    int32_t num_shards) {
    (void)ub_anchor;
    if ASC_IS_AIV {
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t idx = (slot_id * kNumStages + stage) * num_shards + core_id;
        asc_store_dev(progress_blocks + idx, 1);
    }
}

template <typename OutPtr>
__aicore__ inline void mm_wave_publish_aic(
    OutPtr anchor_out,
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t core_id,
    int32_t num_shards) {
    (void)anchor_out;
    if ASC_IS_AIC {
        asc_sync_notify(PIPE_FIX, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_FIX, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t idx = (slot_id * kNumStages + stage) * num_shards + core_id;
        asc_store_dev(progress_blocks + idx, 1);
    }
}

__aicore__ inline void mm_wave_wait_all_impl(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t num_shards) {
    const int32_t base = (slot_id * kNumStages + stage) * num_shards;
    for (int32_t s = 0; s < num_shards; ++s) {
        int32_t spins = 0;
        while (asc_load_dev(progress_blocks + base + s) < 1 && spins < kMaxSpins) {
            mm_backoff(64u);
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline void mm_wave_wait_all_aic(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t num_shards) {
    if ASC_IS_AIC {
        mm_wave_wait_all_impl(progress_blocks, slot_id, stage, num_shards);
    }
}

template <typename UbPtr>
__aicore__ inline void mm_wave_wait_all_aiv(
    UbPtr ub_anchor,
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t stage,
    int32_t num_shards) {
    (void)ub_anchor;
    if ASC_IS_AIV {
        mm_wave_wait_all_impl(progress_blocks, slot_id, stage, num_shards);
    }
}

__aicore__ inline void mm_wait_dispatched_aic(
    __gm__ int32_t* progress_blocks,
    int32_t slot_id,
    int32_t num_shards) {
    if ASC_IS_AIC {
        const int32_t idx = (slot_id * kNumStages + kDispatched) * num_shards;
        int32_t spins = 0;
        while (asc_load_dev(progress_blocks + idx) < 1 && spins < kMaxSpins) {
            mm_backoff(64u);
            ++spins;
        }
        asc_sync_data_barrier(DSB_DDR);
    }
}

// ===========================================================================
// B. Stage 3b Legacy Helper (kept for backward compatibility)
// ===========================================================================

template <typename UbPtr>
__aicore__ inline void mm_aiv1_publish_and_push_wave(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_push_in,
    int32_t wave_idx,
    int32_t ready_row_end,
    int32_t core_id,
    int32_t num_cores,
    int32_t num_stages) {
    if ASC_IS_AIV {
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t prog_idx = ((1 + wave_idx) * kNumStages + kLinear1Ready) * num_cores + core_id;
        asc_store_dev(progress_blocks + prog_idx, 1);

        if (wave_idx <= 0 || asc_load_dev(comm_ctx + 0) == 0) {
            return;
        }
        const int64_t packed_ws          = asc_load_dev(comm_ctx + 7);
        const int32_t world_size         = static_cast<int32_t>(packed_ws & 0xffffffffll);
        const int32_t rows_per_wave      = static_cast<int32_t>(packed_ws >> 32);
        const int32_t row_begin          = (wave_idx - 1) * rows_per_wave;
        int32_t row_end                  = wave_idx * rows_per_wave;
        if (row_end > ready_row_end) {
            row_end = ready_row_end;
        }
        const int32_t count = row_end - row_begin;
        if (count <= 0) {
            return;
        }
        __gm__ uint8_t* local_routed_out = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 1));
        __gm__ int64_t* peer_comb_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 2));
        __gm__ int32_t* pull_src_rank    = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
        __gm__ int32_t* pull_src_tok     = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
        __gm__ int32_t* pull_src_k       = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 5));
        const int64_t packed_dims        = asc_load_dev(comm_ctx + 6);
        const int32_t num_tokens_per_rank = static_cast<int32_t>(packed_dims >> 32);
        const int32_t hidden             = static_cast<int32_t>(packed_dims & 0xffffffffll);

        __gm__ uint8_t* peer_comb[8];
        for (int32_t r = 0; r < world_size; ++r) {
            peer_comb[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_comb_ptrs + r));
        }

        __ubuf__ uint8_t* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(ub_push_in);
        const uint32_t row_bytes = static_cast<uint32_t>(hidden * 2);
        const int32_t stride = mm_coprime_stride(count, world_size * 4);

        int32_t stage = 0;
        for (int32_t linear = core_id; linear < count; linear += num_cores) {
            const int32_t r_idx = row_begin + static_cast<int32_t>((static_cast<int64_t>(linear) * stride) % count);
            const int32_t d_rank = pull_src_rank[r_idx];
            if (d_rank < 0) {
                continue;
            }
            const int32_t d_tok = pull_src_tok[r_idx];
            const int32_t d_k = pull_src_k[r_idx];
            __ubuf__ uint8_t* ub_slot = ub_base + static_cast<uint32_t>(stage) * row_bytes;
            const int64_t src_off = static_cast<int64_t>(r_idx) * static_cast<int64_t>(row_bytes);
            const int64_t dst_slot = static_cast<int64_t>(d_k) * static_cast<int64_t>(num_tokens_per_rank) + d_tok;
            const int64_t dst_off = dst_slot * static_cast<int64_t>(row_bytes);

            const uint8_t lock_id = static_cast<uint8_t>(16 + stage);
            asc_lock(PIPE_MTE2, lock_id);
            asc_copy_gm2ub_align(ub_slot, local_routed_out + src_off, 1, row_bytes, 0, 0, 0,
                                 asc_load_l2_cache_mode::NOTALLOC_DROP, row_bytes, row_bytes);
            asc_unlock(PIPE_MTE2, lock_id);

            asc_lock(PIPE_MTE3, lock_id);
            asc_copy_ub2gm_align(peer_comb[d_rank] + dst_off, ub_slot, 1, row_bytes,
                                 asc_store_l2_cache_mode::NOTALLOC_CLEAN, row_bytes, row_bytes);
            asc_unlock(PIPE_MTE3, lock_id);

            if (++stage == num_stages) {
                stage = 0;
            }
        }
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);
        asc_sync_data_barrier(DSB_DDR);
    }
}

// ===========================================================================
// C. Stage 3c Single Mega-Kernel Helpers (Pull Dispatch + In-UB Hardware SF
//    Transpose + Wave Combine Overlap + Fused Reduce/RMSNorm Epilogue)
// ===========================================================================

// Intra-rank barrier across all `total_aivs` AIVs (no pipe_barrier(PIPE_ALL) overhead)
__aicore__ inline void mm_aiv_barrier_impl(
    __gm__ int32_t* local_aiv_flags,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t tag) {
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(local_aiv_flags + vec_idx, tag);
    for (int32_t i = 0; i < total_aivs; ++i) {
        int32_t spins = 0;
        while (asc_load_dev(local_aiv_flags + i) < tag && spins < kMaxSpins) {
            mm_backoff(32u);
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline void mm_signal_all_peers_impl(
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    asc_sync_data_barrier(DSB_DDR);
    for (int32_t r = 0; r < world_size; ++r) {
        __gm__ int32_t* dst = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(peer_flag_ptrs + r));
        asc_store_dev(dst + slot_offset + my_rank, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

__aicore__ inline void mm_wait_all_peers_impl(
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    __gm__ int32_t* my_flags = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(peer_flag_ptrs + my_rank));
    for (int32_t r = 0; r < world_size; ++r) {
        int32_t spins = 0;
        while (asc_load_dev(my_flags + slot_offset + r) < epoch && spins < kMaxSpins) {
            mm_backoff(64u);
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

// Pull one 16-row quarter (`q` in 0..3) of 64-row tile `tile_idx` inside `[wave_row_begin, wave_row_end)`.
// `x` is streamed through `ub_x_ring` -> `local_routed_x`; `sf` is pulled DIRECTLY into `ub_sf_src[64, sf_k]`.
// When `q == 3`, runs hardware `asc_transto5hd_b16` (16x16 b16 transpose on PIPE_V) -> `ub_sf_dst`
// and emits ONE 2D strided `asc_copy_ub2gm_align` directly into `local_routed_sf` (ZERO `sf_rm` HBM traffic!).
__aicore__ inline void mm_pull_64row_quarter_impl(
    __gm__ int64_t* comm_ctx,
    __ubuf__ uint8_t* ub_buf,
    int32_t ub_bytes,
    int32_t tile_m_base,
    int32_t q,
    uint8_t lock_base) {
    __gm__ int32_t* pull_src_rank = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
    __gm__ int32_t* pull_src_tok  = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
    __gm__ int64_t* peer_x_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 8));
    __gm__ int64_t* peer_xsf_ptrs = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 9));
    __gm__ uint8_t* local_rx      = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 12));
    __gm__ uint8_t* local_rsf     = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 14));

    const int64_t packed_dims     = asc_load_dev(comm_ctx + 6);
    const int32_t hidden          = static_cast<int32_t>(packed_dims & 0xffffffffll);
    const int64_t packed_ws       = asc_load_dev(comm_ctx + 7);
    const int32_t world_size      = static_cast<int32_t>(packed_ws & 0xffffffffll);
    const int64_t packed_trm      = asc_load_dev(comm_ctx + 19);
    const int32_t total_routed_m  = static_cast<int32_t>(packed_trm >> 32);

    __gm__ uint8_t* peer_x[8];
    __gm__ uint8_t* peer_xsf[8];
    for (int32_t r = 0; r < world_size; ++r) {
        peer_x[r]   = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_x_ptrs + r));
        peer_xsf[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_xsf_ptrs + r));
    }

    const int32_t sf_k = hidden / 64;
    const uint32_t sf_bytes = static_cast<uint32_t>(sf_k * 2);
    const uint32_t sf_tile_bytes = static_cast<uint32_t>(64 * sf_bytes);  // 10,240 B for H=5120
    const uint32_t x_bytes = static_cast<uint32_t>(hidden);               // 5,120 B for H=5120

    __ubuf__ uint8_t* ub_sf_src_u8 = ub_buf;
    __ubuf__ uint8_t* ub_sf_dst_u8 = ub_buf + sf_tile_bytes;
    __ubuf__ uint8_t* ub_x_ring    = ub_buf + 2u * sf_tile_bytes;
    int32_t num_x_stages = (ub_bytes - static_cast<int32_t>(2u * sf_tile_bytes)) / static_cast<int32_t>(x_bytes);
    if (num_x_stages > 10) {
        num_x_stages = 10;
    }
    if (num_x_stages < 2) {
        num_x_stages = 2;
    }

    int32_t stage = 0;
    const int32_t j_begin = q * 16;
    const int32_t j_end   = j_begin + 16;
    for (int32_t j = j_begin; j < j_end; ++j) {
        // Coprime permutation across 64 rows spreads peer UBMEM pulls across all 8 HCCS links
        const int32_t j_perm = (j * 17) & 63;
        const int32_t r_idx = tile_m_base + j_perm;
        const int32_t s_rank = pull_src_rank[r_idx];
        if (s_rank < 0) {
            continue;
        }
        const int32_t s_tok = pull_src_tok[r_idx];
        __ubuf__ uint8_t* ub_x_slot = ub_x_ring + static_cast<uint32_t>(stage) * x_bytes;
        const int64_t src_x_off  = static_cast<int64_t>(s_tok) * static_cast<int64_t>(x_bytes);
        const int64_t src_sf_off = static_cast<int64_t>(s_tok) * static_cast<int64_t>(sf_bytes);
        const int64_t dst_x_off  = static_cast<int64_t>(r_idx) * static_cast<int64_t>(x_bytes);

        const uint8_t lock_id = static_cast<uint8_t>(lock_base + stage);
        asc_lock(PIPE_MTE2, lock_id);
        asc_copy_gm2ub_align(ub_x_slot, peer_x[s_rank] + src_x_off, 1, x_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, x_bytes, x_bytes);
        asc_copy_gm2ub_align(ub_sf_src_u8 + static_cast<uint32_t>(j_perm) * sf_bytes,
                             peer_xsf[s_rank] + src_sf_off, 1, sf_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, sf_bytes, sf_bytes);
        asc_unlock(PIPE_MTE2, lock_id);

        asc_lock(PIPE_MTE3, lock_id);
        asc_copy_ub2gm_align(local_rx + dst_x_off, ub_x_slot, 1, x_bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, x_bytes, x_bytes);
        asc_unlock(PIPE_MTE3, lock_id);

        if (++stage == num_x_stages) {
            stage = 0;
        }
    }

    // Drain MTE3 for x_ring on quarter exit so next caller/SwiGLU/tile sees clean locks & UB
    if (q == 3) {
        // All 64 rows of SF for this tile are now in `ub_sf_src_u8`!
        // Hardware 16x16 b16 transpose on PIPE_V (`asc_transto5hd_b16`, rep=4) -> `ub_sf_dst_u8`
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID5);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID5);

        __ubuf__ int16_t* ub_src = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_src_u8);
        __ubuf__ int16_t* ub_dst = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_dst_u8);
        if ((sf_k & 15) == 0) {
            const int32_t num_k_blks = sf_k / 16;
            for (int32_t kb = 0; kb < num_k_blks; ++kb) {
                const int32_t k0 = kb * 16;
                __ubuf__ int16_t* src_lo[8];
                __ubuf__ int16_t* src_hi[8];
                __ubuf__ int16_t* dst_lo[8];
                __ubuf__ int16_t* dst_hi[8];
                for (int32_t i = 0; i < 8; ++i) {
                    src_lo[i] = ub_src + i * sf_k + k0;
                    src_hi[i] = ub_src + (i + 8) * sf_k + k0;
                    dst_lo[i] = ub_dst + (k0 + i) * 64;
                    dst_hi[i] = ub_dst + (k0 + i + 8) * 64;
                }
                asc_set_va_reg(VA0, src_lo);
                asc_set_va_reg(VA1, src_hi);
                asc_set_va_reg(VA2, dst_lo);
                asc_set_va_reg(VA3, dst_hi);
                asc_transto5hd_b16(VA2, VA0, static_cast<uint8_t>(4), static_cast<uint16_t>(1), static_cast<uint16_t>(sf_k));
            }
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
        } else {
            asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID5);
            asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID5);
            for (int32_t k = 0; k < sf_k; ++k) {
                __ubuf__ int16_t* dst_row = ub_dst + k * 64;
                for (int32_t j = 0; j < 64; ++j) {
                    dst_row[j] = ub_src[j * sf_k + k];
                }
            }
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID5);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID5);
        }

        const uint64_t col_stride = static_cast<uint64_t>(total_routed_m) * 2ull;
        const int64_t col_off = static_cast<int64_t>(tile_m_base) * 2;
        asc_copy_ub2gm_align(local_rsf + col_off, ub_sf_dst_u8,
                             static_cast<uint16_t>(sf_k), 128u,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             col_stride, 128u);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
}

// Helper: compute exact row range `[row_begin, row_end)` for wave `w`
__aicore__ inline void mm_get_wave_rows(
    __gm__ int64_t* comm_ctx,
    int32_t w,
    int32_t& row_begin,
    int32_t& row_end) {
    const int64_t packed_trm  = asc_load_dev(comm_ctx + 19);
    const int32_t total_m     = static_cast<int32_t>(packed_trm >> 32);
    const int64_t packed_pull = asc_load_dev(comm_ctx + 21);
    const int32_t rpw         = static_cast<int32_t>(packed_pull & 0xffffffffll);
    row_begin = w * rpw;
    row_end   = (w + 1) * rpw;
    if (row_begin > total_m) {
        row_begin = total_m;
    }
    if (row_end > total_m) {
        row_end = total_m;
    }
}

// Stage 3d-v4: Pull ONE 16-row tile (`tile_m_base .. tile_m_base + 15`) using FULL UB (`8` X stages on AIV1 84KB!)
// with 7 KB SF src+dst + continuous `asc_lock` X Pull (takes ~10 us, fits cleanly inside a ~22 us AIC L1 tile!).
__aicore__ inline void mm_pull_single_16row_tile(
    __gm__ int64_t* comm_ctx,
    __ubuf__ uint8_t* ub_buf,
    int32_t ub_bytes,
    int32_t tile_m_base,
    uint8_t lock_base) {
    __gm__ int64_t* peer_x_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 8));
    __gm__ int64_t* peer_xsf_ptrs = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 9));
    __gm__ uint8_t* local_rx      = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 12));
    __gm__ uint8_t* local_rsf     = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 14));
    __gm__ int32_t* pull_src_rank = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
    __gm__ int32_t* pull_src_tok  = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
    const int64_t packed_dims     = asc_load_dev(comm_ctx + 6);
    const int32_t hidden          = static_cast<int32_t>(packed_dims & 0xffffffffll);
    const int64_t packed_ws       = asc_load_dev(comm_ctx + 7);
    const int32_t world_size      = static_cast<int32_t>(packed_ws & 0xffffffffll);
    const int64_t packed_trm      = asc_load_dev(comm_ctx + 19);
    const int32_t total_routed_m  = static_cast<int32_t>(packed_trm >> 32);

    __gm__ uint8_t* peer_x[8];
    __gm__ uint8_t* peer_xsf[8];
    for (int32_t r = 0; r < world_size; ++r) {
        peer_x[r]   = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_x_ptrs + r));
        peer_xsf[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_xsf_ptrs + r));
    }

    const int32_t sf_k = hidden / 64;
    const uint32_t sf_bytes = static_cast<uint32_t>(sf_k * 2);
    const uint32_t sf_16_bytes = static_cast<uint32_t>(16 * sf_bytes);  // 3,584 B for H=7168
    const uint32_t x_bytes = static_cast<uint32_t>(hidden);             // 7,168 B for H=7168

    __ubuf__ uint8_t* ub_sf_src_u8 = ub_buf;
    __ubuf__ uint8_t* ub_sf_dst_u8 = ub_buf + sf_16_bytes;
    __ubuf__ uint8_t* ub_x_ring    = ub_buf + 2u * sf_16_bytes;
    int32_t num_x_stages = (ub_bytes - static_cast<int32_t>(2u * sf_16_bytes)) / static_cast<int32_t>(x_bytes);
    if (num_x_stages > 8) {
        num_x_stages = 8;
    }
    if (num_x_stages < 2) {
        num_x_stages = 2;
    }

    int32_t x_seq = 0;
    for (int32_t j = 0; j < 16; ++j) {
        const int32_t j_perm = (j * 5) & 15;
        const int32_t r_idx  = tile_m_base + j_perm;
        const int32_t s_rank = pull_src_rank[r_idx];
        if (s_rank < 0) {
            continue;
        }
        const int32_t s_tok = pull_src_tok[r_idx];
        const int32_t stage = x_seq % num_x_stages;
        ++x_seq;
        __ubuf__ uint8_t* ub_x_slot = ub_x_ring + static_cast<uint32_t>(stage) * x_bytes;
        const int64_t src_x_off  = static_cast<int64_t>(s_tok) * static_cast<int64_t>(x_bytes);
        const int64_t src_sf_off = static_cast<int64_t>(s_tok) * static_cast<int64_t>(sf_bytes);
        const int64_t dst_x_off  = static_cast<int64_t>(r_idx) * static_cast<int64_t>(x_bytes);

        const uint8_t lock_id = static_cast<uint8_t>(lock_base + stage);
        asc_lock(PIPE_MTE2, lock_id);
        asc_copy_gm2ub_align(ub_x_slot, peer_x[s_rank] + src_x_off, 1, x_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, x_bytes, x_bytes);
        asc_copy_gm2ub_align(ub_sf_src_u8 + static_cast<uint32_t>(j_perm) * sf_bytes,
                             peer_xsf[s_rank] + src_sf_off, 1, sf_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, sf_bytes, sf_bytes);
        asc_unlock(PIPE_MTE2, lock_id);

        asc_lock(PIPE_MTE3, lock_id);
        asc_copy_ub2gm_align(local_rx + dst_x_off, ub_x_slot, 1, x_bytes,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, x_bytes, x_bytes);
        asc_unlock(PIPE_MTE3, lock_id);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);

    __ubuf__ int16_t* ub_src = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_src_u8);
    __ubuf__ int16_t* ub_dst = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_dst_u8);
    if ((sf_k & 15) == 0) {
        const int32_t num_k_blks = sf_k / 16;
        for (int32_t kb = 0; kb < num_k_blks; ++kb) {
            const int32_t k0 = kb * 16;
            __ubuf__ int16_t* src_lo[8];
            __ubuf__ int16_t* src_hi[8];
            __ubuf__ int16_t* dst_lo[8];
            __ubuf__ int16_t* dst_hi[8];
            for (int32_t i = 0; i < 8; ++i) {
                src_lo[i] = ub_src + i * sf_k + k0;
                src_hi[i] = ub_src + (i + 8) * sf_k + k0;
                dst_lo[i] = ub_dst + (k0 + i) * 16;
                dst_hi[i] = ub_dst + (k0 + i + 8) * 16;
            }
            asc_set_va_reg(VA0, src_lo);
            asc_set_va_reg(VA1, src_hi);
            asc_set_va_reg(VA2, dst_lo);
            asc_set_va_reg(VA3, dst_hi);
            asc_transto5hd_b16(VA2, VA0, static_cast<uint8_t>(1), static_cast<uint16_t>(0), static_cast<uint16_t>(0));
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID4);
    } else {
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID6);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID6);
        for (int32_t k = 0; k < sf_k; ++k) {
            __ubuf__ int16_t* dst_row = ub_dst + k * 16;
            for (int32_t j = 0; j < 16; ++j) {
                dst_row[j] = ub_src[j * sf_k + k];
            }
        }
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID4);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID4);
    }

    const uint64_t col_stride = static_cast<uint64_t>(total_routed_m) * 2ull;
    const int64_t col_off = static_cast<int64_t>(tile_m_base) * 2;
    asc_copy_ub2gm_align(local_rsf + col_off, ub_sf_dst_u8,
                         static_cast<uint16_t>(sf_k), 32u,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         col_stride, 32u);
    asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
    asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
}

// Stage 3d-v4: Pull ALL remaining 16-row tiles `[t_start, my_tiles)` of wave `w` for `core_id`
// using DOUBLE-BUFFERED 16-row SF (`14 KB` total) + 6-stage (AIV0) / 8-stage (AIV1)
// continuous-ring `asc_lock` X Pull, then publish kDispatched(1 + w).
__aicore__ inline void mm_pull_wave_finish_and_publish(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    __ubuf__ uint8_t* ub_buf,
    int32_t ub_bytes,
    int32_t w,
    int32_t t_start,
    int32_t core_id,
    int32_t num_cores,
    uint8_t lock_base) {
    int32_t row_begin = 0, row_end = 0;
    mm_get_wave_rows(comm_ctx, w, row_begin, row_end);
    const int32_t num_tiles = (row_end - row_begin) / 16;
    const int32_t my_tiles = (num_tiles > core_id) ? ((num_tiles - 1 - core_id) / num_cores + 1) : 0;

    if (t_start < my_tiles) {
        __gm__ int64_t* peer_x_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 8));
        __gm__ int64_t* peer_xsf_ptrs = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 9));
        __gm__ uint8_t* local_rx      = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 12));
        __gm__ uint8_t* local_rsf     = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 14));
        __gm__ int32_t* pull_src_rank = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
        __gm__ int32_t* pull_src_tok  = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
        const int64_t packed_dims     = asc_load_dev(comm_ctx + 6);
        const int32_t hidden          = static_cast<int32_t>(packed_dims & 0xffffffffll);
        const int64_t packed_ws       = asc_load_dev(comm_ctx + 7);
        const int32_t world_size      = static_cast<int32_t>(packed_ws & 0xffffffffll);
        const int64_t packed_trm      = asc_load_dev(comm_ctx + 19);
        const int32_t total_routed_m  = static_cast<int32_t>(packed_trm >> 32);

        __gm__ uint8_t* peer_x[8];
        __gm__ uint8_t* peer_xsf[8];
        for (int32_t r = 0; r < world_size; ++r) {
            peer_x[r]   = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_x_ptrs + r));
            peer_xsf[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_xsf_ptrs + r));
        }

        const int32_t sf_k = hidden / 64;
        const uint32_t sf_bytes = static_cast<uint32_t>(sf_k * 2);
        const uint32_t sf_16_bytes = static_cast<uint32_t>(16 * sf_bytes);  // 3,584 B for H=7168
        const uint32_t x_bytes = static_cast<uint32_t>(hidden);             // 7,168 B for H=7168

        __ubuf__ uint8_t* ub_sf_src_u8[2] = { ub_buf, ub_buf + 2u * sf_16_bytes };
        __ubuf__ uint8_t* ub_sf_dst_u8[2] = { ub_buf + sf_16_bytes, ub_buf + 3u * sf_16_bytes };
        __ubuf__ uint8_t* ub_x_ring       = ub_buf + 4u * sf_16_bytes;
        int32_t num_x_stages = (ub_bytes - static_cast<int32_t>(4u * sf_16_bytes)) / static_cast<int32_t>(x_bytes);
        if (num_x_stages > 8) {
            num_x_stages = 8;
        }
        if (num_x_stages < 2) {
            num_x_stages = 2;
        }

        // Double-buffered SF credits (EVENT_ID4/5 exclusively, net 0 on exit!)
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID5);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID4);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID5);

        const uint64_t col_stride = static_cast<uint64_t>(total_routed_m) * 2ull;
        int32_t x_seq = 0;

        for (int32_t local_t = t_start; local_t < my_tiles; ++local_t) {
            const int32_t bank = local_t & 1;
            const event_t ev   = (bank == 0) ? EVENT_ID4 : EVENT_ID5;
            const int32_t tile_idx    = core_id + local_t * num_cores;
            const int32_t tile_m_base = row_begin + tile_idx * 16;

            asc_sync_wait(PIPE_V, PIPE_MTE2, ev);
            for (int32_t j = 0; j < 16; ++j) {
                const int32_t j_perm = (j * 5) & 15;
                const int32_t r_idx  = tile_m_base + j_perm;
                const int32_t s_rank = pull_src_rank[r_idx];
                if (s_rank < 0) {
                    continue;
                }
                const int32_t s_tok = pull_src_tok[r_idx];
                const int32_t stage = x_seq % num_x_stages;
                ++x_seq;
                __ubuf__ uint8_t* ub_x_slot = ub_x_ring + static_cast<uint32_t>(stage) * x_bytes;
                const int64_t src_x_off  = static_cast<int64_t>(s_tok) * static_cast<int64_t>(x_bytes);
                const int64_t src_sf_off = static_cast<int64_t>(s_tok) * static_cast<int64_t>(sf_bytes);
                const int64_t dst_x_off  = static_cast<int64_t>(r_idx) * static_cast<int64_t>(x_bytes);

                const uint8_t lock_id = static_cast<uint8_t>(lock_base + stage);
                asc_lock(PIPE_MTE2, lock_id);
                asc_copy_gm2ub_align(ub_x_slot, peer_x[s_rank] + src_x_off, 1, x_bytes, 0, 0, 0,
                                     asc_load_l2_cache_mode::NOTALLOC_DROP, x_bytes, x_bytes);
                asc_copy_gm2ub_align(ub_sf_src_u8[bank] + static_cast<uint32_t>(j_perm) * sf_bytes,
                                     peer_xsf[s_rank] + src_sf_off, 1, sf_bytes, 0, 0, 0,
                                     asc_load_l2_cache_mode::NOTALLOC_DROP, sf_bytes, sf_bytes);
                asc_unlock(PIPE_MTE2, lock_id);

                asc_lock(PIPE_MTE3, lock_id);
                asc_copy_ub2gm_align(local_rx + dst_x_off, ub_x_slot, 1, x_bytes,
                                     asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, x_bytes, x_bytes);
                asc_unlock(PIPE_MTE3, lock_id);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);

            asc_sync_wait(PIPE_MTE2, PIPE_V, ev);
            asc_sync_wait(PIPE_MTE3, PIPE_V, ev);

            __ubuf__ int16_t* ub_src = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_src_u8[bank]);
            __ubuf__ int16_t* ub_dst = reinterpret_cast<__ubuf__ int16_t*>(ub_sf_dst_u8[bank]);
            if ((sf_k & 15) == 0) {
                const int32_t num_k_blks = sf_k / 16;
                for (int32_t kb = 0; kb < num_k_blks; ++kb) {
                    const int32_t k0 = kb * 16;
                    __ubuf__ int16_t* src_lo[8];
                    __ubuf__ int16_t* src_hi[8];
                    __ubuf__ int16_t* dst_lo[8];
                    __ubuf__ int16_t* dst_hi[8];
                    for (int32_t i = 0; i < 8; ++i) {
                        src_lo[i] = ub_src + i * sf_k + k0;
                        src_hi[i] = ub_src + (i + 8) * sf_k + k0;
                        dst_lo[i] = ub_dst + (k0 + i) * 16;
                        dst_hi[i] = ub_dst + (k0 + i + 8) * 16;
                    }
                    asc_set_va_reg(VA0, src_lo);
                    asc_set_va_reg(VA1, src_hi);
                    asc_set_va_reg(VA2, dst_lo);
                    asc_set_va_reg(VA3, dst_hi);
                    asc_transto5hd_b16(VA2, VA0, static_cast<uint8_t>(1), static_cast<uint16_t>(0), static_cast<uint16_t>(0));
                }
                asc_sync_notify(PIPE_V, PIPE_MTE2, ev);
                asc_sync_notify(PIPE_V, PIPE_MTE3, ev);
            } else {
                asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID6);
                asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID6);
                for (int32_t k = 0; k < sf_k; ++k) {
                    __ubuf__ int16_t* dst_row = ub_dst + k * 16;
                    for (int32_t j = 0; j < 16; ++j) {
                        dst_row[j] = ub_src[j * sf_k + k];
                    }
                }
                asc_sync_notify(PIPE_S, PIPE_MTE2, ev);
                asc_sync_notify(PIPE_S, PIPE_MTE3, ev);
                // Re-balance PIPE_V events since fallback used PIPE_S
                asc_sync_wait(PIPE_S, PIPE_MTE2, ev);
                asc_sync_notify(PIPE_V, PIPE_MTE2, ev);
                asc_sync_wait(PIPE_S, PIPE_MTE3, ev);
                asc_sync_notify(PIPE_V, PIPE_MTE3, ev);
            }

            asc_sync_wait(PIPE_V, PIPE_MTE3, ev);
            const int64_t col_off = static_cast<int64_t>(tile_m_base) * 2;
            asc_copy_ub2gm_align(local_rsf + col_off, ub_sf_dst_u8[bank],
                                 static_cast<uint16_t>(sf_k), 32u,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 col_stride, 32u);
            asc_sync_notify(PIPE_MTE3, PIPE_V, ev);
        }

        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID5);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID4);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(DSB_DDR);
    const int32_t prog_idx = ((1 + w) * kNumStages + kDispatched) * num_cores + core_id;
    asc_store_dev(progress_blocks + prog_idx, 1);
}

// Push a subset `[k_start, k_end)` of `worker_id`'s strided rows in `[row_begin, row_end)` over UBMEM.
// Stage 3d: `drain_mte3=false` issues pure async MTE2->MTE3 `asc_lock` DMA with ZERO PIPE_MTE3->PIPE_S stall!
__aicore__ inline void mm_push_combine_subset_impl(
    __gm__ int64_t* comm_ctx,
    __ubuf__ uint8_t* ub_buf,
    int32_t ub_bytes,
    int32_t row_begin,
    int32_t row_end,
    int32_t worker_id,
    int32_t num_workers,
    int32_t k_start,
    int32_t k_end,
    uint8_t lock_base,
    bool drain_mte3 = true) {
    const int32_t count = row_end - row_begin;
    if (count <= 0 || k_start >= k_end) {
        return;
    }
    const int32_t my_rows = (count > worker_id) ? ((count - 1 - worker_id) / num_workers + 1) : 0;
    if (k_start >= my_rows) {
        return;
    }
    if (k_end > my_rows) {
        k_end = my_rows;
    }

    __gm__ uint8_t* local_routed_out = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 1));
    __gm__ int64_t* peer_comb_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 2));
    __gm__ int32_t* pull_src_rank    = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 3));
    __gm__ int32_t* pull_src_tok     = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 4));
    __gm__ int32_t* pull_src_k       = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 5));
    const int64_t packed_dims        = asc_load_dev(comm_ctx + 6);
    const int32_t num_tokens_per_rank = static_cast<int32_t>(packed_dims >> 32);
    const int32_t hidden             = static_cast<int32_t>(packed_dims & 0xffffffffll);
    const int64_t packed_ws          = asc_load_dev(comm_ctx + 7);
    const int32_t world_size         = static_cast<int32_t>(packed_ws & 0xffffffffll);
    const bool    layout_tkh         = (asc_load_dev(comm_ctx + 0) == 2);
    const int32_t num_topk           = layout_tkh ? static_cast<int32_t>(asc_load_dev(comm_ctx + 20) & 0xffffffffll) : 0;

    __gm__ uint8_t* peer_comb[8];
    for (int32_t r = 0; r < world_size; ++r) {
        peer_comb[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_comb_ptrs + r));
    }

    const uint32_t row_bytes = static_cast<uint32_t>(hidden * 2);
    int32_t num_stages = ub_bytes / static_cast<int32_t>(row_bytes);
    if (num_stages > 8) {
        num_stages = 8;
    }
    if (num_stages < 2) {
        num_stages = 2;
    }
    const int32_t stride = mm_coprime_stride(count, world_size * 4);

    for (int32_t k = k_start; k < k_end; ++k) {
        const int32_t stage = k % num_stages;
        const int32_t linear = worker_id + k * num_workers;
        const int32_t r_idx = row_begin + static_cast<int32_t>((static_cast<int64_t>(linear) * stride) % count);
        const int32_t d_rank = pull_src_rank[r_idx];
        if (d_rank < 0) {
            continue;
        }
        const int32_t d_tok = pull_src_tok[r_idx];
        const int32_t d_k   = pull_src_k[r_idx];

        __ubuf__ uint8_t* ub_slot = ub_buf + static_cast<uint32_t>(stage) * row_bytes;
        const int64_t src_off  = static_cast<int64_t>(r_idx) * static_cast<int64_t>(row_bytes);
        const int64_t dst_slot = layout_tkh
                                     ? (static_cast<int64_t>(d_tok) * static_cast<int64_t>(num_topk) + d_k)
                                     : (static_cast<int64_t>(d_k) * static_cast<int64_t>(num_tokens_per_rank) + d_tok);
        const int64_t dst_off  = dst_slot * static_cast<int64_t>(row_bytes);

        const uint8_t lock_id = static_cast<uint8_t>(lock_base + stage);
        asc_lock(PIPE_MTE2, lock_id);
        asc_copy_gm2ub_align(ub_slot, local_routed_out + src_off, 1, row_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NOTALLOC_DROP, row_bytes, row_bytes);
        asc_unlock(PIPE_MTE2, lock_id);

        asc_lock(PIPE_MTE3, lock_id);
        asc_copy_ub2gm_align(peer_comb[d_rank] + dst_off, ub_slot, 1, row_bytes,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, row_bytes, row_bytes);
        asc_unlock(PIPE_MTE3, lock_id);
    }
    if (drain_mte3) {
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);
    }
}

// ===========================================================================
// D. Stage 3d-v4 Unrolled 2D-DMA Vector SIMD Reduce & RMSNorm (`__simd_vf__`)
// ===========================================================================

// Fully-unrolled 6 routed + 1 shared BF16 -> FP32 chunk reduction + sq_acc update
// ZERO nested `for (r)` loop -> full BiSheng vector software pipelining!
__simd_vf__ inline void vf_reduce6_plus_shared_chunk_f32(
    __ubuf__ bfloat16_t* in6,   // [6, chunk] contiguous
    __ubuf__ bfloat16_t* sh_c,  // [chunk]
    __ubuf__ float* acc_c,      // [chunk]
    __ubuf__ float* sq_out,     // [64] partial sq_acc
    uint32_t chunk,
    bool reset_sq) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_float sq_acc;
    if (reset_sq) {
        asc_duplicate_scalar(sq_acc, 0.0f);
    } else {
        asc_loadalign(sq_acc, sq_out);
    }
    for (uint32_t c = 0; c < chunk; c += 128) {
        vector_bfloat16_t x0, x1, x2, x3, x4, x5, xs;
        vector_float a0, a1, v0, v1, s0, s1;
        asc_loadalign(x0, in6 + 0 * chunk + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(a0), reinterpret_cast<vector_bfloat16_t&>(a1), zero_bf16, x0);
        asc_loadalign(x1, in6 + 1 * chunk + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, x1);
        asc_add(a0, a0, v0, mask_b32);
        asc_add(a1, a1, v1, mask_b32);
        asc_loadalign(x2, in6 + 2 * chunk + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, x2);
        asc_add(a0, a0, v0, mask_b32);
        asc_add(a1, a1, v1, mask_b32);
        asc_loadalign(x3, in6 + 3 * chunk + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, x3);
        asc_add(a0, a0, v0, mask_b32);
        asc_add(a1, a1, v1, mask_b32);
        asc_loadalign(x4, in6 + 4 * chunk + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, x4);
        asc_add(a0, a0, v0, mask_b32);
        asc_add(a1, a1, v1, mask_b32);
        asc_loadalign(x5, in6 + 5 * chunk + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, x5);
        asc_add(a0, a0, v0, mask_b32);
        asc_add(a1, a1, v1, mask_b32);
        asc_loadalign(xs, sh_c + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, xs);
        asc_add(a0, a0, v0, mask_b32);
        asc_add(a1, a1, v1, mask_b32);
        asc_storealign(acc_c + c, a0, mask_b32);
        asc_storealign(acc_c + c + 64, a1, mask_b32);
        asc_mul(s0, a0, a0, mask_b32);
        asc_mul(s1, a1, a1, mask_b32);
        asc_add(sq_acc, sq_acc, s0, mask_b32);
        asc_add(sq_acc, sq_acc, s1, mask_b32);
    }
    asc_storealign(sq_out, sq_acc, mask_b32);
}

__simd_vf__ inline void vf_rmsnorm_apply_f32(
    __ubuf__ float* acc,
    __ubuf__ float* sq_in,
    __ubuf__ bfloat16_t* rms_w,
    __ubuf__ bfloat16_t* out_bf16,
    uint32_t hidden,
    float rms_eps) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_float sq_acc, inv_rms, one;
    asc_loadalign(sq_acc, sq_in);
    asc_reduce_sum(inv_rms, sq_acc, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / static_cast<float>(hidden), mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_float a0, a1, w0, w1;
        vector_bfloat16_t w_bf16, o0, o1;
        asc_loadalign(a0, acc + c);
        asc_loadalign(a1, acc + c + 64);
        asc_loadalign(w_bf16, rms_w + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(w0), reinterpret_cast<vector_bfloat16_t&>(w1), zero_bf16, w_bf16);
        asc_mul(a0, a0, inv_rms, mask_b32);
        asc_mul(a1, a1, inv_rms, mask_b32);
        asc_mul(a0, a0, w0, mask_b32);
        asc_mul(a1, a1, w1, mask_b32);
        asc_float2bfloat16_rn(o0, a0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c), reinterpret_cast<vector_float&>(o0), mask_b32);
        asc_float2bfloat16_rn(o1, a1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c + 64), reinterpret_cast<vector_float&>(o1), mask_b32);
    }
}

__simd_vf__ inline void vf_cast_f32_to_bf16_flat(
    __ubuf__ float* acc,
    __ubuf__ bfloat16_t* out_bf16,
    uint32_t hidden) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_float a0, a1;
        vector_bfloat16_t o0, o1;
        asc_loadalign(a0, acc + c);
        asc_loadalign(a1, acc + c + 64);
        asc_float2bfloat16_rn(o0, a0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c), reinterpret_cast<vector_float&>(o0), mask_b32);
        asc_float2bfloat16_rn(o1, a1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_bf16 + c + 64), reinterpret_cast<vector_float&>(o1), mask_b32);
    }
}

// General fallback for non-(K=6, Shared=1) shapes
__simd_vf__ inline void vf_accum_1row_bf16_to_f32(
    __ubuf__ bfloat16_t* in_bf16,
    __ubuf__ float* acc,
    uint32_t hidden,
    bool is_first) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_bfloat16_t val;
        vector_float v0, v1;
        asc_loadalign(val, in_bf16 + c);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0), reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, val);
        if (!is_first) {
            vector_float a0, a1;
            asc_loadalign(a0, acc + c);
            asc_loadalign(a1, acc + c + 64);
            asc_add(v0, a0, v0, mask_b32);
            asc_add(v1, a1, v1, mask_b32);
        }
        asc_storealign(acc + c, v0, mask_b32);
        asc_storealign(acc + c + 64, v1, mask_b32);
    }
}

__simd_vf__ inline void vf_sq_sum_f32(
    __ubuf__ float* acc,
    __ubuf__ float* sq_out,
    uint32_t hidden) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float sq_acc;
    asc_duplicate_scalar(sq_acc, 0.0f);
    for (uint32_t c = 0; c < hidden; c += 128) {
        vector_float a0, a1, s0, s1;
        asc_loadalign(a0, acc + c);
        asc_loadalign(a1, acc + c + 64);
        asc_mul(s0, a0, a0, mask_b32);
        asc_mul(s1, a1, a1, mask_b32);
        asc_add(sq_acc, sq_acc, s0, mask_b32);
        asc_add(sq_acc, sq_acc, s1, mask_b32);
    }
    asc_storealign(sq_out, sq_acc, mask_b32);
}

// ===========================================================================
// E. Stage 3c Top-Level Entry Points Called from Single Persistent MixedKernel
// ===========================================================================

// 1) Called on `sid == 0` (AIV0) at t=0: overlaps Wave 0..(aiv0_pull_waves-1) Pull Dispatch
//    with Phase 1 Shared Expert FFN (AIC + AIV1)!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_aiv0_pull_initial_waves(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv0_in,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    if ASC_IS_AIV {
        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_trm  = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves   = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_pull = asc_load_dev(comm_ctx + 21);
        int32_t aiv0_waves        = static_cast<int32_t>(packed_pull >> 32);
        if (aiv0_waves > num_waves) {
            aiv0_waves = num_waves;
        }
        __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv0_in);
        for (int32_t w = 0; w < aiv0_waves; ++w) {
            mm_pull_wave_finish_and_publish(comm_ctx, progress_blocks, ub_buf, ub_bytes, w, 0, core_id, num_cores, 0u);
        }
    }
}

// 2) Called on `sid == 1` (AIV1) right after Shared Linear1 SwiGLU:
//    Publishes Shared kLinear1Ready immediately so AIC+AIV1 enter Routed Wave 0 with ZERO delay!
//    (Shared Linear2 now runs concurrently with Phase 3 Final-Wave Combine Push!)
template <typename UbPtr>
__aicore__ inline void mm_stage3c_aiv1_publish_shared_and_pull(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv1_in,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    (void)comm_ctx;
    (void)ub_aiv1_in;
    (void)ub_bytes;
    if ASC_IS_AIV {
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t idx = (0 * kNumStages + kLinear1Ready) * num_cores + core_id;
        asc_store_dev(progress_blocks + idx, 1);
    }
}

// 3) Called on `sid == 1` (AIV1) inside Wave `wave` Routed Linear1 loop STRICTLY AFTER each T.Stage(0) SwiGLU tile!
//    Stage 3d-v4: Uses FULL 84 KB UB (`8` X stages for Pull, `6` BF16 stages for Push)!
//      - First `pull_tiles` iterations (`t_it < pull_tiles`): pull 1x 16-row tile of `pull_w` (~10 us) and publish `kDispatched`!
//      - Remaining iterations (`t_it >= pull_tiles`): fire `l1_push_step` async Combine Push rows (`drain_mte3=false`) of `wave - 1`!
template <typename AnchorPtr, typename UbPtr>
__aicore__ inline void mm_stage3c_aiv1_l1_tile_comm(
    AnchorPtr swiglu_anchor,
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv1_in,
    int32_t wave,
    int32_t t_it,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    (void)swiglu_anchor;
    if ASC_IS_AIV {
        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_trm     = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves      = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_pull    = asc_load_dev(comm_ctx + 21);
        const int32_t pre_waves      = static_cast<int32_t>(packed_pull >> 32);
        const int64_t packed_step    = asc_load_dev(comm_ctx + 22);
        const int32_t aiv0_comb_rows = static_cast<int32_t>(packed_step >> 32);
        const int32_t l1_push_step   = static_cast<int32_t>(packed_step & 0xffffffffll);
        __ubuf__ uint8_t* ub_buf     = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv1_in);

        const int32_t pull_w = wave + pre_waves;
        int32_t pull_rb = 0, pull_re = 0, pull_tiles = 0;
        if (pull_w < num_waves) {
            mm_get_wave_rows(comm_ctx, pull_w, pull_rb, pull_re);
            const int32_t total_t = (pull_re - pull_rb) / 16;
            pull_tiles = (total_t > core_id) ? ((total_t - 1 - core_id) / num_cores + 1) : 0;
        }

        if (t_it < pull_tiles) {
            if (t_it == 0 && wave > 1) {
                // Drain any in-flight async Combine Push from wave - 2 before reusing ub_buf for Pull
                asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
                asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);
            }
            const int32_t tile_idx = core_id + t_it * num_cores;
            mm_pull_single_16row_tile(comm_ctx, ub_buf, ub_bytes, pull_rb + tile_idx * 16, 16u);
            if (t_it + 1 == pull_tiles) {
                asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
                asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
                asc_sync_data_barrier(DSB_DDR);
                const int32_t prog_idx = ((1 + pull_w) * kNumStages + kDispatched) * num_cores + core_id;
                asc_store_dev(progress_blocks + prog_idx, 1);
            }
        } else if (wave > 0 && l1_push_step > 0) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, wave - 1, rb, re);
            const int32_t push_it = t_it - pull_tiles;
            const int32_t k0 = aiv0_comb_rows + push_it * l1_push_step;
            const int32_t k1 = k0 + l1_push_step;
            mm_push_combine_subset_impl(
                comm_ctx, ub_buf, ub_bytes, rb, re,
                core_id, num_cores, k0, k1, 16u, /*drain_mte3=*/false);
        }
    }
}

// 4) Called on `sid == 1` (AIV1) right after Wave `wave` Routed Linear1 loop:
//    FIRST publishes `kLinear1Ready(1 + wave)` to release AIC for Routed Linear2,
//    THEN finishes any remaining tiles of `pull_w` (if `num_l1_tiles < pull_tiles`) with FULL 84 KB UB,
//    AND fires all remaining Wave `wave - 1` Combine rows asynchronously (`drain_mte3=false`) with FULL 84 KB UB!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_aiv1_publish_and_comm_wave(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv1_in,
    int32_t wave,
    int32_t num_l1_tiles,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    if ASC_IS_AIV {
        // Step 1: Publish kLinear1Ready FIRST (never stalled behind comm!)
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
        asc_sync_data_barrier(DSB_DDR);
        const int32_t prog_idx = ((1 + wave) * kNumStages + kLinear1Ready) * num_cores + core_id;
        asc_store_dev(progress_blocks + prog_idx, 1);

        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_trm     = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves      = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_pull    = asc_load_dev(comm_ctx + 21);
        const int32_t pre_waves      = static_cast<int32_t>(packed_pull >> 32);
        const int64_t packed_step    = asc_load_dev(comm_ctx + 22);
        const int32_t aiv0_comb_rows = static_cast<int32_t>(packed_step >> 32);
        const int32_t l1_push_step   = static_cast<int32_t>(packed_step & 0xffffffffll);
        __ubuf__ uint8_t* ub_buf     = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv1_in);

        const int32_t pull_w = wave + pre_waves;
        int32_t pull_tiles = 0;
        if (pull_w < num_waves) {
            int32_t pull_rb = 0, pull_re = 0;
            mm_get_wave_rows(comm_ctx, pull_w, pull_rb, pull_re);
            const int32_t total_t = (pull_re - pull_rb) / 16;
            pull_tiles = (total_t > core_id) ? ((total_t - 1 - core_id) / num_cores + 1) : 0;
            if (num_l1_tiles < pull_tiles) {
                if (num_l1_tiles == 0 && wave > 1) {
                    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
                    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);
                }
                mm_pull_wave_finish_and_publish(comm_ctx, progress_blocks, ub_buf, ub_bytes, pull_w, num_l1_tiles, core_id, num_cores, 16u);
            } else if (pull_tiles == 0) {
                const int32_t d_idx = ((1 + pull_w) * kNumStages + kDispatched) * num_cores + core_id;
                asc_store_dev(progress_blocks + d_idx, 1);
            }
        }

        // Fire all remaining Wave `wave - 1` Combine rows asynchronously with FULL 84 KB UB (`6` stages)!
        if (wave > 0) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, wave - 1, rb, re);
            const int32_t push_iters_done = (num_l1_tiles > pull_tiles) ? (num_l1_tiles - pull_tiles) : 0;
            const int32_t k_done = aiv0_comb_rows + ((l1_push_step > 0) ? (push_iters_done * l1_push_step) : 0);
            mm_push_combine_subset_impl(
                comm_ctx, ub_buf, ub_bytes, rb, re,
                core_id, num_cores, k_done, 0x3fffffff, 16u, /*drain_mte3=*/false);
        }
    }
}

// 4b) Stage 3d AIV0 Dual-Core Cooperative Combine Push:
//     `fp4_anchor` (ub_fp4) prevents AutoSchedule from hoisting half_idx=1 above Routed L2!
template <typename AnchorPtr, typename UbPtr>
__aicore__ inline void mm_stage3d_aiv0_coop_combine(
    AnchorPtr fp4_anchor,
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_aiv0_in,
    int32_t wave,
    int32_t half_idx,
    int32_t core_id,
    int32_t num_cores,
    int32_t ub_bytes) {
    (void)fp4_anchor;
    if ASC_IS_AIV {
        if (wave <= 0 || asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int64_t packed_step    = asc_load_dev(comm_ctx + 22);
        const int32_t aiv0_comb_rows = static_cast<int32_t>(packed_step >> 32);
        if (aiv0_comb_rows <= 0) {
            return;
        }
        const int32_t mid = aiv0_comb_rows >> 1;
        const int32_t k0  = (half_idx == 0) ? 0 : mid;
        const int32_t k1  = (half_idx == 0) ? mid : aiv0_comb_rows;
        if (k0 >= k1) {
            return;
        }
        if (half_idx == 0) {
            mm_wave_wait_all_impl(progress_blocks, 1 + (wave - 1), kLinear2Ready, num_cores);
        }
        int32_t rb = 0, re = 0;
        mm_get_wave_rows(comm_ctx, wave - 1, rb, re);
        __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_aiv0_in);
        mm_push_combine_subset_impl(
            comm_ctx, ub_buf, ub_bytes, rb, re,
            core_id, num_cores, k0, k1, 0u, /*drain_mte3=*/false);
    }
}

// 5) Fused Single-Kernel Phase 3 Epilogue across ALL 64 AIVs:
//    - Waits final wave kLinear2Ready (+ Shared kLinear2Ready)
//    - Pushes final wave Combine rows over UBMEM (64 AIVs)
//    - Local 64-AIV barrier + 8-Card Peer Signal/Wait
//    - 2-Stage Double-Buffered FP32 Combine Reduce + Resident-Weight UB RMSNorm (`__simd_vf__`)
//    - Local 64-AIV barrier + Self-reset `gm_progress` for the next call!
template <typename UbPtr>
__aicore__ inline void mm_stage3c_epilogue_all(
    __gm__ int64_t* comm_ctx,
    __gm__ int32_t* progress_blocks,
    UbPtr ub_buf_in,
    int32_t core_id,
    int32_t sid,
    int32_t num_cores,
    int32_t ub_bytes,
    int32_t epoch,
    float rms_eps) {
    if ASC_IS_AIV {
        if (asc_load_dev(comm_ctx + 0) != 2) {
            return;
        }
        const int32_t total_aivs = num_cores * 2;
        const int32_t vec_idx = core_id * 2 + sid;
        const uint8_t lock_base = (sid == 0) ? 0u : 16u;
        __ubuf__ uint8_t* ub_buf = reinterpret_cast<__ubuf__ uint8_t*>(ub_buf_in);

        const int64_t packed_dims  = asc_load_dev(comm_ctx + 6);
        const int32_t num_tokens   = static_cast<int32_t>(packed_dims >> 32);
        const int32_t hidden       = static_cast<int32_t>(packed_dims & 0xffffffffll);
        const int64_t packed_ws    = asc_load_dev(comm_ctx + 7);
        const int32_t world_size   = static_cast<int32_t>(packed_ws & 0xffffffffll);
        const int64_t packed_trm   = asc_load_dev(comm_ctx + 19);
        const int32_t num_waves    = static_cast<int32_t>(packed_trm & 0xffffffffll);
        const int64_t packed_rk    = asc_load_dev(comm_ctx + 20);
        const int32_t my_rank      = static_cast<int32_t>(packed_rk >> 32);
        const int32_t num_topk     = static_cast<int32_t>(packed_rk & 0xffffffffll);
        const int64_t packed_flags = asc_load_dev(comm_ctx + 23);
        const bool has_shared      = ((packed_flags >> 32) & 1ll) != 0;
        const bool enable_rmsnorm  = ((packed_flags >> 32) & 2ll) != 0;

        __gm__ int64_t* peer_flag_ptrs   = reinterpret_cast<__gm__ int64_t*>(asc_load_dev(comm_ctx + 10));
        __gm__ int32_t* local_aiv_flags  = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(comm_ctx + 11));
        __gm__ uint8_t* gm_combine_in    = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 15));
        __gm__ uint8_t* gm_shared_out    = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 16));
        __gm__ uint8_t* gm_rms_w         = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 17));
        __gm__ uint8_t* gm_final_out     = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(comm_ctx + 18));

        // 1) Wait ONLY for AIC to finish final Routed Wave Linear2 (Shared Linear2 runs IN PARALLEL with Steps 2-3!)
        if (num_waves > 0) {
            mm_wave_wait_all_impl(progress_blocks, 1 + (num_waves - 1), kLinear2Ready, num_cores);
        }

        // Drain any in-flight async Combine Push DMAs from waves 0..num_waves-2 before reusing full ub_buf
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID6);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID6);

        // 2) All 64 AIVs push the final wave's Combine rows over UBMEM CONCURRENTLY with AIC Shared Linear2!
        if (num_waves > 0) {
            int32_t rb = 0, re = 0;
            mm_get_wave_rows(comm_ctx, num_waves - 1, rb, re);
            mm_push_combine_subset_impl(
                comm_ctx, ub_buf, ub_bytes, rb, re,
                vec_idx, total_aivs,
                0, 0x3fffffff, lock_base, /*drain_mte3=*/true);
        }
        asc_sync_data_barrier(DSB_DDR);

        // 3) Local 64-AIV barrier + 8-Card Peer Signal/Wait (slot_offset = 16) — still overlapping Shared Linear2!
        mm_aiv_barrier_impl(local_aiv_flags, vec_idx, total_aivs, epoch * 2 - 1);
        if (vec_idx == 0) {
            mm_signal_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 16, epoch);
        }
        mm_wait_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 16, epoch);

        // 3.5) Ensure concurrent AIC Shared Linear2 has completed before reading gm_shared_out (0 ns if already done!)
        if (has_shared) {
            mm_wave_wait_all_impl(progress_blocks, 0, kLinear2Ready, num_cores);
        }

        // 4) Stage 3d-v4 Unrolled 2D-DMA Double-Buffered FP32 Combine Reduce + Resident-Weight UB RMSNorm!
        //    100% single-version UB (`ub_aiv0_comm` 60KB / `ub_comb_push` 84KB — ZERO AutoSchedule conflict!):
        //      - ub_rms (14 KB, loaded ONCE before token loop -> ZERO per-token rms_w reload!)
        //      - ub_acc (28 KB FP32) + ub_sq (256 B)
        //      - ub_c[0..1]: 2D-DMA loads all 6 routed rows in ONE DMA + 1 shared DMA!
        //        - AIV0 (60 KB): chunk = 512 (7 * 1 KB x 2 = 14 KB -> total 56.25 KB <= 60 KB!)
        //        - AIV1 (84 KB): chunk = 1024 (7 * 2 KB x 2 = 28 KB -> total 70.25 KB <= 84 KB!)
        //      - Contiguous token block `[t0, t1)` per AIV + `ci+1` double-buffered prefetch (~250 us at T=4096!)
        const uint32_t bf16_row_bytes = static_cast<uint32_t>(hidden * 2);
        const uint32_t f32_row_bytes  = static_cast<uint32_t>(hidden * 4);
        const int32_t per_aiv = (num_tokens + total_aivs - 1) / total_aivs;
        const int32_t t0 = vec_idx * per_aiv;
        const int32_t t1 = (t0 + per_aiv < num_tokens) ? (t0 + per_aiv) : num_tokens;

        const uint32_t fixed_ub = bf16_row_bytes + f32_row_bytes + 256u;
        uint32_t fast_chunk = 0u;
        if (num_topk == 6 && has_shared && static_cast<uint32_t>(ub_bytes) >= fixed_ub + bf16_row_bytes) {
            const uint32_t rem_ub = static_cast<uint32_t>(ub_bytes) - fixed_ub;
            if ((hidden % 1024) == 0 && rem_ub >= 2u * 7u * 1024u * 2u) {
                fast_chunk = 1024u;
            } else if ((hidden % 512) == 0 && rem_ub >= 2u * 7u * 512u * 2u) {
                fast_chunk = 512u;
            }
        }

        if (fast_chunk > 0u) {
            const uint32_t cb = fast_chunk * 2u;
            const uint32_t num_chunks = static_cast<uint32_t>(hidden) / fast_chunk;
            __ubuf__ bfloat16_t* ub_rms = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_buf);
            __ubuf__ float*      ub_acc = reinterpret_cast<__ubuf__ float*>(ub_buf + bf16_row_bytes);
            __ubuf__ float*      ub_sq  = reinterpret_cast<__ubuf__ float*>(ub_buf + bf16_row_bytes + f32_row_bytes);
            __ubuf__ bfloat16_t* ub_c[2] = {
                reinterpret_cast<__ubuf__ bfloat16_t*>(ub_buf + fixed_ub),
                reinterpret_cast<__ubuf__ bfloat16_t*>(ub_buf + fixed_ub + 7u * cb),
            };

            if (enable_rmsnorm && t0 < t1) {
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_rms), gm_rms_w,
                                     1, bf16_row_bytes, 0, 0, 0,
                                     asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, bf16_row_bytes, bf16_row_bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID6);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID6);
            }

            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID5);
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);

            const int64_t tok_comb_stride = 6ll * static_cast<int64_t>(bf16_row_bytes);
            for (int32_t t = t0; t < t1; ++t) {
                const int64_t t_comb = static_cast<int64_t>(t) * tok_comb_stride;
                const int64_t t_sh   = static_cast<int64_t>(t) * static_cast<int64_t>(bf16_row_bytes);

                // Prefetch chunk 0 into ub_c[0] (wait previous token's MTE3 store out of ub_c[0..1])
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_c[0]),
                                     gm_combine_in + t_comb,
                                     6, cb, 0, 0, 0,
                                     asc_load_l2_cache_mode::NOTALLOC_DROP, bf16_row_bytes, cb);
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_c[0] + 6u * fast_chunk),
                                     gm_shared_out + t_sh,
                                     1, cb, 0, 0, 0,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, cb, cb);
                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);

                for (uint32_t ci = 0; ci < num_chunks; ++ci) {
                    const uint32_t cur = ci & 1u;
                    const uint32_t nxt = cur ^ 1u;
                    const event_t ev_cur = (cur == 0u) ? EVENT_ID4 : EVENT_ID5;
                    const event_t ev_nxt = (nxt == 0u) ? EVENT_ID4 : EVENT_ID5;

                    if (ci + 1u < num_chunks) {
                        const uint32_t n_off = (ci + 1u) * cb;
                        asc_sync_wait(PIPE_V, PIPE_MTE2, ev_nxt);
                        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_c[nxt]),
                                             gm_combine_in + t_comb + n_off,
                                             6, cb, 0, 0, 0,
                                             asc_load_l2_cache_mode::NOTALLOC_DROP, bf16_row_bytes, cb);
                        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_c[nxt] + 6u * fast_chunk),
                                             gm_shared_out + t_sh + n_off,
                                             1, cb, 0, 0, 0,
                                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, cb, cb);
                        asc_sync_notify(PIPE_MTE2, PIPE_V, ev_nxt);
                    }

                    asc_sync_wait(PIPE_MTE2, PIPE_V, ev_cur);
                    vf_reduce6_plus_shared_chunk_f32(
                        ub_c[cur], ub_c[cur] + 6u * fast_chunk,
                        ub_acc + ci * fast_chunk, ub_sq, fast_chunk, ci == 0u);
                    asc_sync_notify(PIPE_V, PIPE_MTE2, ev_cur);
                }

                // Both ub_c[0..1] (total >= 14 KB) are now free -> write full BF16 output row to ub_c[0]!
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
                asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID5);
                if (enable_rmsnorm) {
                    vf_rmsnorm_apply_f32(ub_acc, ub_sq, ub_rms, ub_c[0], static_cast<uint32_t>(hidden), rms_eps);
                } else {
                    vf_cast_f32_to_bf16_flat(ub_acc, ub_c[0], static_cast<uint32_t>(hidden));
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
                asc_copy_ub2gm_align(gm_final_out + t_sh,
                                     reinterpret_cast<__ubuf__ uint8_t*>(ub_c[0]),
                                     1, bf16_row_bytes,
                                     asc_store_l2_cache_mode::NOTALLOC_CLEAN, bf16_row_bytes, bf16_row_bytes);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
                asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID5);
            }

            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID5);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
        } else {
            // General fallback for arbitrary K / has_shared
            __ubuf__ float*      ub_acc = reinterpret_cast<__ubuf__ float*>(ub_buf);
            __ubuf__ float*      ub_sq  = reinterpret_cast<__ubuf__ float*>(ub_buf + f32_row_bytes);
            __ubuf__ bfloat16_t* ub_in0 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_buf + f32_row_bytes + 256u);
            __ubuf__ bfloat16_t* ub_in1 = reinterpret_cast<__ubuf__ bfloat16_t*>(ub_buf + f32_row_bytes + 256u + bf16_row_bytes);
            const int32_t num_inputs = num_topk + (has_shared ? 1 : 0);
            const int64_t tok_comb_stride = static_cast<int64_t>(num_topk) * static_cast<int64_t>(bf16_row_bytes);
            for (int32_t t = t0; t < t1; ++t) {
                const int64_t t_off = static_cast<int64_t>(t) * static_cast<int64_t>(bf16_row_bytes);
                const int64_t t_comb = static_cast<int64_t>(t) * tok_comb_stride;
                for (int32_t inp = 0; inp < num_inputs; ++inp) {
                    __gm__ uint8_t* src = (inp < num_topk)
                                              ? (gm_combine_in + t_comb + static_cast<int64_t>(inp) * static_cast<int64_t>(bf16_row_bytes))
                                              : (gm_shared_out + t_off);
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_in0), src,
                                         1, bf16_row_bytes, 0, 0, 0,
                                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bf16_row_bytes, bf16_row_bytes);
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    vf_accum_1row_bf16_to_f32(ub_in0, ub_acc, static_cast<uint32_t>(hidden), inp == 0);
                    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID4);
                }
                if (enable_rmsnorm) {
                    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_in1), gm_rms_w,
                                         1, bf16_row_bytes, 0, 0, 0,
                                         asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, bf16_row_bytes, bf16_row_bytes);
                    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    vf_sq_sum_f32(ub_acc, ub_sq, static_cast<uint32_t>(hidden));
                    vf_rmsnorm_apply_f32(ub_acc, ub_sq, ub_in1, ub_in0, static_cast<uint32_t>(hidden), rms_eps);
                } else {
                    vf_cast_f32_to_bf16_flat(ub_acc, ub_in0, static_cast<uint32_t>(hidden));
                }
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID5);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID5);
                asc_copy_ub2gm_align(gm_final_out + t_off, reinterpret_cast<__ubuf__ uint8_t*>(ub_in0),
                                     1, bf16_row_bytes,
                                     asc_store_l2_cache_mode::NOTALLOC_CLEAN, bf16_row_bytes, bf16_row_bytes);
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            }
        }

        // 5) Final local 64-AIV barrier + parallel reset of `gm_progress` + inter-rank retirement barrier
        //    (guarantees all peers have retired `combine_in` before any rank starts epoch+1!)
        mm_aiv_barrier_impl(local_aiv_flags, vec_idx, total_aivs, epoch * 2);
        const int32_t reset_slots = num_waves + 4;
        for (int32_t b = vec_idx; b < reset_slots; b += total_aivs) {
            const int32_t base = b * kNumStages * num_cores;
            for (int32_t st = 0; st < kNumStages; ++st) {
                for (int32_t s = 0; s < num_cores; ++s) {
                    asc_store_dev(progress_blocks + base + st * num_cores + s, 0);
                }
            }
        }
        asc_sync_data_barrier(DSB_DDR);
        if (vec_idx == 0) {
            mm_signal_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 32, epoch);
        }
        mm_wait_all_peers_impl(peer_flag_ptrs, my_rank, world_size, 32, epoch);
    }
}

}  // namespace mega_moe_hooks
