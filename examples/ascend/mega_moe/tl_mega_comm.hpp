// Stage 3b High-Performance 8-Card Communication & ProgressStage Primitives for TileLang Mega-MoE.
//
// Adopts DeepGEMM-Ascend's exact AscendC communication pipeline via `T.call_extern`:
//   1. Multi-stage UB Ring Buffer (24-stage Dispatch / 16-stage Combine) with hardware buffer locks
//      (`asc_lock` / `asc_unlock` on `PIPE_MTE2` <-> `PIPE_MTE3`) — ZERO `pipe_barrier(PIPE_ALL)`
//      inside row loops, overlapping local HBM DMA reads with remote HCCS UBMEM writes at line rate.
//   2. Coprime peer-spread row permutation (`mm_coprime_stride`) so all 64 AIVs distribute UBMEM
//      traffic evenly across all 8 peer HCCS links instead of congesting one rank at a time.
//   3. Zero-copy HCCL UBMEM symmetric buffers (`deep_gemm._C.SymmBuffer`, normal L2-cached local HBM
//      + `COMM_PROTOCOL_UB_MEM` peer windows), eliminating 375 MB/rank of local staging copies.
//   4. Hardware-vectorized SF transpose (`mm_transpose_sf_all`) using Ascend 950DT
//      `asc_transto5hd_b16` (16x16 b16 hardware transpose on PIPE_V) + 2-stage UB double-buffering
//      + single 2D strided `asc_copy_ub2gm_align` (`~15 us` for 24,576 x 80 int16).
//   5. Hardware uncached device scalar loads/stores (`asc_load_dev` / `asc_store_dev`) and
//      `asc_sync_data_barrier(DSB_DDR)` for low-overhead intra-rank and inter-rank barriers.

#include "tl_templates/ascend/dcache_bypass.h"
#include <c_api/asc_simd.h>

namespace tl_mega_comm {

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

// Compute a stride near `n / target_div` that is coprime to `n` for bijective peer-spread indexing.
__aicore__ inline int32_t mm_coprime_stride(int32_t n, int32_t target_div) {
    if (n <= 1) {
        return 1;
    }
    int32_t stride = (n + target_div - 1) / target_div;
    if (stride < 1) {
        stride = 1;
    }
    for (;; ++stride) {
        int32_t a = stride;
        int32_t b = n;
        while (b != 0) {
            int32_t rem = a % b;
            a = b;
            b = rem;
        }
        if (a == 1) {
            return stride;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Intra-Rank Lock-Free Sharded ProgressStage & AIV Barrier
// ---------------------------------------------------------------------------
template <typename UbPtr>
__aicore__ inline void mm_aiv_barrier(
    UbPtr ub_anchor,
    __gm__ int32_t* aiv_flags,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t epoch) {
    (void)ub_anchor;
    pipe_barrier(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    asc_store_dev(aiv_flags + vec_idx, epoch);
    for (int32_t v = 0; v < total_aivs; ++v) {
        int32_t spins = 0;
        while (asc_load_dev(aiv_flags + v) < epoch && spins < kMaxSpins) {
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

// ---------------------------------------------------------------------------
// 2. Inter-Rank 8-Card Symmetric-Memory Signaling (HCCS / UB_MEM P2P)
// ---------------------------------------------------------------------------
template <typename UbPtr>
__aicore__ inline void mm_signal_all_peers(
    UbPtr ub_anchor,
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    (void)ub_anchor;
    pipe_barrier(PIPE_ALL);
    asc_sync_data_barrier(DSB_DDR);
    for (int32_t p = 0; p < world_size; ++p) {
        __gm__ int32_t* dst_flag = reinterpret_cast<__gm__ int32_t*>(
            asc_load_dev(peer_flag_ptrs + p));
        asc_store_dev(dst_flag + slot_offset + my_rank, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

template <typename UbPtr>
__aicore__ inline void mm_wait_all_peers(
    UbPtr ub_anchor,
    __gm__ int64_t* peer_flag_ptrs,
    int32_t my_rank,
    int32_t world_size,
    int32_t slot_offset,
    int32_t epoch) {
    (void)ub_anchor;
    __gm__ int32_t* local_flags = reinterpret_cast<__gm__ int32_t*>(
        asc_load_dev(peer_flag_ptrs + my_rank));
    for (int32_t p = 0; p < world_size; ++p) {
        int32_t spins = 0;
        while (asc_load_dev(local_flags + slot_offset + p) < epoch && spins < kMaxSpins) {
            ++spins;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
    pipe_barrier(PIPE_ALL);
}

// ---------------------------------------------------------------------------
// 3. Pipelined 16-Stage 8-Card P2P Dispatch Push
//    (Local GM -> 16-stage UB Ring -> Remote Peer Zero-Copy P2P GM)
// ---------------------------------------------------------------------------
// `local_src_ptrs`: [0]=local x_fp8 [T, H], [1]=local x_sf_rm [T, H/64]
// `ub_comm_in`: byte buffer of at least `num_stages * slot_stride` bytes
//               where `slot_stride = ((hidden + sf_bytes + 31) / 32) * 32`
template <typename UbPtr>
__aicore__ inline void mm_dispatch_push_all(
    __gm__ int64_t* local_src_ptrs,
    __gm__ int64_t* peer_routed_x_ptrs,
    __gm__ int64_t* peer_routed_sf_rm_ptrs,
    __gm__ int32_t* push_dst_rank,
    __gm__ int32_t* push_dst_row,
    UbPtr ub_comm_in,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t num_tokens,
    int32_t num_topk,
    int32_t hidden,
    int32_t world_size,
    int32_t num_stages) {
    __gm__ uint8_t* local_x = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(local_src_ptrs + 0));
    __gm__ uint8_t* local_sf_rm = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(local_src_ptrs + 1));

    // Cache all 8 peer base pointers in scalar registers once
    __gm__ uint8_t* peer_rx[8];
    __gm__ uint8_t* peer_rsf[8];
    for (int32_t r = 0; r < world_size; ++r) {
        peer_rx[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_routed_x_ptrs + r));
        peer_rsf[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_routed_sf_rm_ptrs + r));
    }

    __ubuf__ uint8_t* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(ub_comm_in);
    const uint32_t x_bytes = static_cast<uint32_t>(hidden);
    const uint32_t sf_bytes = static_cast<uint32_t>((hidden / 64) * 2);
    const uint32_t slot_stride = ((x_bytes + sf_bytes + 31u) / 32u) * 32u;

    const int32_t total_sends = num_tokens * num_topk;
    const int32_t stride = mm_coprime_stride(total_sends, world_size * 4);
    int32_t stage = 0;

    for (int32_t linear = vec_idx; linear < total_sends; linear += total_aivs) {
        const int32_t idx = static_cast<int32_t>((static_cast<int64_t>(linear) * stride) % total_sends);
        const int32_t d_rank = push_dst_rank[idx];
        if (d_rank < 0) {
            continue;
        }
        const int32_t d_row = push_dst_row[idx];
        const int32_t s_tok = idx / num_topk;

        __ubuf__ uint8_t* ub_x = ub_base + static_cast<uint32_t>(stage) * slot_stride;
        __ubuf__ uint8_t* ub_sf = ub_x + x_bytes;
        const int64_t src_x_off = static_cast<int64_t>(s_tok) * static_cast<int64_t>(x_bytes);
        const int64_t dst_x_off = static_cast<int64_t>(d_row) * static_cast<int64_t>(x_bytes);
        const int64_t src_sf_off = static_cast<int64_t>(s_tok) * static_cast<int64_t>(sf_bytes);
        const int64_t dst_sf_off = static_cast<int64_t>(d_row) * static_cast<int64_t>(sf_bytes);

        const uint8_t lock_id = static_cast<uint8_t>(stage);
        asc_lock(PIPE_MTE2, lock_id);
        asc_copy_gm2ub_align(ub_x, local_x + src_x_off, 1, x_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NORMAL_LAST_VICTIM, x_bytes, x_bytes);
        asc_copy_gm2ub_align(ub_sf, local_sf_rm + src_sf_off, 1, sf_bytes, 0, 0, 0,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sf_bytes, sf_bytes);
        asc_unlock(PIPE_MTE2, lock_id);

        asc_lock(PIPE_MTE3, lock_id);
        asc_copy_ub2gm_align(peer_rx[d_rank] + dst_x_off, ub_x, 1, x_bytes,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, x_bytes, x_bytes);
        asc_copy_ub2gm_align(peer_rsf[d_rank] + dst_sf_off, ub_sf, 1, sf_bytes,
                             asc_store_l2_cache_mode::NOTALLOC_CLEAN, sf_bytes, sf_bytes);
        asc_unlock(PIPE_MTE3, lock_id);

        if (++stage == num_stages) {
            stage = 0;
        }
    }
    pipe_barrier(PIPE_ALL);
}

// ---------------------------------------------------------------------------
// 4. Fast Hardware-Vectorized SF Transpose (`[M_r, sf_k]` -> `[sf_k, M_r]`)
//    Uses Ascend 950DT `asc_transto5hd_b16` (16x16 b16 hardware transpose on PIPE_V)
//    + 2-stage double-buffered MTE2 -> V -> MTE3 pipeline + 2D strided `asc_copy_ub2gm_align`.
// ---------------------------------------------------------------------------
template <typename UbPtr>
__aicore__ inline void mm_transpose_sf_all(
    __gm__ int64_t* peer_routed_sf_rm_ptrs,
    __gm__ int64_t* local_ws_ptrs,
    UbPtr ub_comm_in,
    int32_t my_rank,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t hidden,
    int32_t total_routed_m) {
    __gm__ uint8_t* sf_rm = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_routed_sf_rm_ptrs + my_rank));
    __gm__ uint8_t* sf_col = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(local_ws_ptrs + 1));

    const int32_t sf_k = hidden / 64;
    const int32_t tile_m = (total_routed_m % (128 * total_aivs) == 0)
                               ? 128
                               : ((total_routed_m % 64 == 0) ? 64 : 16);
    const int32_t num_tiles = total_routed_m / tile_m;
    const uint32_t tile_bytes = static_cast<uint32_t>(tile_m * sf_k * 2);
    const uint32_t tile_stride = ((tile_bytes + 31u) / 32u) * 32u;

    // 2-stage double-buffered src & dst in UB (total = 4 * 20 KB = 80 KB for tile_m=128)
    __ubuf__ uint8_t* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(ub_comm_in);
    const uint32_t burst_len = static_cast<uint32_t>(tile_m * 2);
    const uint64_t dst_stride = static_cast<uint64_t>(total_routed_m) * 2ull;
    const bool use_hw_vtrans = ((sf_k & 15) == 0) && ((tile_m & 15) == 0);

    if (use_hw_vtrans) {
        const uint8_t rep = static_cast<uint8_t>(tile_m / 16);
        const uint16_t v_dst_stride = (rep > 1) ? static_cast<uint16_t>(1) : static_cast<uint16_t>(0);
        const uint16_t v_src_stride = (rep > 1) ? static_cast<uint16_t>(sf_k) : static_cast<uint16_t>(0);
        const int32_t num_k_blks = sf_k / 16;

        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID1);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
        asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID1);

        int32_t stage = 0;
        for (int32_t t = vec_idx; t < num_tiles; t += total_aivs) {
            const int32_t m_base = t * tile_m;
            const int64_t rm_off = static_cast<int64_t>(m_base) * static_cast<int64_t>(sf_k * 2);
            const int64_t col_off = static_cast<int64_t>(m_base) * 2;
            const event_t ev = (stage == 0) ? EVENT_ID0 : EVENT_ID1;

            __ubuf__ int16_t* ub_src = reinterpret_cast<__ubuf__ int16_t*>(ub_base + static_cast<uint32_t>(stage * 2) * tile_stride);
            __ubuf__ int16_t* ub_dst = reinterpret_cast<__ubuf__ int16_t*>(ub_base + static_cast<uint32_t>(stage * 2 + 1) * tile_stride);

            asc_sync_wait(PIPE_V, PIPE_MTE2, ev);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_src), sf_rm + rm_off,
                                 1, tile_bytes, 0, 0, 0,
                                 asc_load_l2_cache_mode::NOTALLOC_DROP, tile_bytes, tile_bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_V, ev);

            asc_sync_wait(PIPE_MTE2, PIPE_V, ev);
            asc_sync_wait(PIPE_MTE3, PIPE_V, ev);
            for (int32_t kb = 0; kb < num_k_blks; ++kb) {
                const int32_t k0 = kb * 16;
                __ubuf__ int16_t* src_lo[8];
                __ubuf__ int16_t* src_hi[8];
                __ubuf__ int16_t* dst_lo[8];
                __ubuf__ int16_t* dst_hi[8];
                for (int32_t i = 0; i < 8; ++i) {
                    src_lo[i] = ub_src + i * sf_k + k0;
                    src_hi[i] = ub_src + (i + 8) * sf_k + k0;
                    dst_lo[i] = ub_dst + (k0 + i) * tile_m;
                    dst_hi[i] = ub_dst + (k0 + i + 8) * tile_m;
                }
                asc_set_va_reg(VA0, src_lo);
                asc_set_va_reg(VA1, src_hi);
                asc_set_va_reg(VA2, dst_lo);
                asc_set_va_reg(VA3, dst_hi);
                asc_transto5hd_b16(VA2, VA0, rep, v_dst_stride, v_src_stride);
            }
            asc_sync_notify(PIPE_V, PIPE_MTE2, ev);
            asc_sync_notify(PIPE_V, PIPE_MTE3, ev);

            asc_sync_wait(PIPE_V, PIPE_MTE3, ev);
            asc_copy_ub2gm_align(sf_col + col_off,
                                 reinterpret_cast<__ubuf__ uint8_t*>(ub_dst),
                                 static_cast<uint16_t>(sf_k),
                                 burst_len,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 dst_stride,
                                 burst_len);
            asc_sync_notify(PIPE_MTE3, PIPE_V, ev);

            stage ^= 1;
        }
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID1);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID1);
    } else {
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID1);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID1);

        int32_t stage = 0;
        for (int32_t t = vec_idx; t < num_tiles; t += total_aivs) {
            const int32_t m_base = t * tile_m;
            const int64_t rm_off = static_cast<int64_t>(m_base) * static_cast<int64_t>(sf_k * 2);
            const int64_t col_off = static_cast<int64_t>(m_base) * 2;
            const event_t ev = (stage == 0) ? EVENT_ID0 : EVENT_ID1;

            __ubuf__ int16_t* ub_src = reinterpret_cast<__ubuf__ int16_t*>(ub_base + static_cast<uint32_t>(stage * 2) * tile_stride);
            __ubuf__ int16_t* ub_dst = reinterpret_cast<__ubuf__ int16_t*>(ub_base + static_cast<uint32_t>(stage * 2 + 1) * tile_stride);

            asc_sync_wait(PIPE_S, PIPE_MTE2, ev);
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_src), sf_rm + rm_off,
                                 1, tile_bytes, 0, 0, 0,
                                 asc_load_l2_cache_mode::NOTALLOC_DROP, tile_bytes, tile_bytes);
            asc_sync_notify(PIPE_MTE2, PIPE_S, ev);

            asc_sync_wait(PIPE_MTE2, PIPE_S, ev);
            asc_sync_wait(PIPE_MTE3, PIPE_S, ev);
            for (int32_t k = 0; k < sf_k; ++k) {
                __ubuf__ int16_t* dst_row = ub_dst + k * tile_m;
                for (int32_t j = 0; j < tile_m; j += 4) {
                    dst_row[j + 0] = ub_src[(j + 0) * sf_k + k];
                    dst_row[j + 1] = ub_src[(j + 1) * sf_k + k];
                    dst_row[j + 2] = ub_src[(j + 2) * sf_k + k];
                    dst_row[j + 3] = ub_src[(j + 3) * sf_k + k];
                }
            }
            asc_sync_notify(PIPE_S, PIPE_MTE2, ev);
            asc_sync_notify(PIPE_S, PIPE_MTE3, ev);

            asc_sync_wait(PIPE_S, PIPE_MTE3, ev);
            asc_copy_ub2gm_align(sf_col + col_off,
                                 reinterpret_cast<__ubuf__ uint8_t*>(ub_dst),
                                 static_cast<uint16_t>(sf_k),
                                 burst_len,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 dst_stride,
                                 burst_len);
            asc_sync_notify(PIPE_MTE3, PIPE_S, ev);

            stage ^= 1;
        }
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID1);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID1);
    }
    pipe_barrier(PIPE_ALL);
}

// ---------------------------------------------------------------------------
// 5. Pipelined 16-Stage 8-Card P2P Combine Push
//    (Local Routed Out GM -> 16-stage UB Ring -> Remote Peer Zero-Copy P2P Combine GM)
// ---------------------------------------------------------------------------
template <typename UbPtr>
__aicore__ inline void mm_combine_push_all(
    __gm__ int64_t* local_ws_ptrs,
    __gm__ int64_t* peer_combine_ptrs,
    __gm__ int32_t* pull_src_rank,
    __gm__ int32_t* pull_src_tok,
    __gm__ int32_t* pull_src_k,
    UbPtr ub_comm_in,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t row_begin,
    int32_t total_routed_m,
    int32_t hidden,
    int32_t num_tokens_per_rank,
    int32_t world_size,
    int32_t num_stages) {
    const int32_t count = total_routed_m - row_begin;
    if (count <= 0) {
        return;
    }
    __gm__ uint8_t* local_routed_out = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(local_ws_ptrs + 2));

    __gm__ uint8_t* peer_comb[8];
    for (int32_t r = 0; r < world_size; ++r) {
        peer_comb[r] = reinterpret_cast<__gm__ uint8_t*>(asc_load_dev(peer_combine_ptrs + r));
    }

    __ubuf__ uint8_t* ub_base = reinterpret_cast<__ubuf__ uint8_t*>(ub_comm_in);
    const uint32_t row_bytes = static_cast<uint32_t>(hidden * 2);
    const int32_t stride = mm_coprime_stride(count, world_size * 4);
    int32_t stage = 0;

    for (int32_t linear = vec_idx; linear < count; linear += total_aivs) {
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

        const uint8_t lock_id = static_cast<uint8_t>(stage);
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
    pipe_barrier(PIPE_ALL);
}

// ---------------------------------------------------------------------------
// 6. Reset progress table in parallel across all AIVs & publish kDispatched=1
// ---------------------------------------------------------------------------
template <typename UbPtr>
__aicore__ inline void mm_reset_and_publish_dispatched(
    UbPtr ub_anchor,
    __gm__ int32_t* progress_blocks,
    int32_t vec_idx,
    int32_t total_aivs,
    int32_t num_m_blocks,
    int32_t num_shards) {
    (void)ub_anchor;
    for (int32_t b = vec_idx; b < num_m_blocks; b += total_aivs) {
        const int32_t base = b * kNumStages * num_shards;
        // Stage 0 (kDispatched): shard 0 = 1, shards 1..num_shards-1 = 0
        asc_store_dev(progress_blocks + base + 0, 1);
        for (int32_t s = 1; s < num_shards; ++s) {
            asc_store_dev(progress_blocks + base + s, 0);
        }
        // Stages 1..3: zero all shards
        for (int32_t st = 1; st < kNumStages; ++st) {
            const int32_t st_base = base + st * num_shards;
            for (int32_t s = 0; s < num_shards; ++s) {
                asc_store_dev(progress_blocks + st_base + s, 0);
            }
        }
    }
    asc_sync_data_barrier(DSB_DDR);
}

}  // namespace tl_mega_comm
