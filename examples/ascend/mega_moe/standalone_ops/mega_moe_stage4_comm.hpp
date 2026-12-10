// Stage 4 Communication, Unified Symmetric Workspace, SIMT Metadata, Interleaved Scheduler,
// Hardware MTE3 Progress Atomic, Dispatch Pull, Combine Push, and Early/Final Streaming
// Combine Reduce + RMSNorm for TileLang Mega-MoE (1:1 AscendC Parity on 8x Ascend950DT).
//
// Compile-time configuration macros (injected by tilelang_mega_moe_stage4.py):
//   TL_S4_NUM_RANKS, TL_S4_NUM_EXPERTS, TL_S4_NUM_SHARED_EXPERTS,
//   TL_S4_NUM_MAX_TOKENS, TL_S4_NUM_TOPK, TL_S4_HIDDEN, TL_S4_INTERMEDIATE,
//   TL_S4_HAS_RMS_NORM

#include <cstdint>
#include <type_traits>

#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <simt_api/common_functions.h>
#include <simt_api/device_functions.h>
#include <utils/debug/asc_assert.h>

#ifndef TL_S4_NUM_RANKS
#define TL_S4_NUM_RANKS 8
#endif
#ifndef TL_S4_NUM_EXPERTS
#define TL_S4_NUM_EXPERTS 384
#endif
#ifndef TL_S4_NUM_SHARED_EXPERTS
#define TL_S4_NUM_SHARED_EXPERTS 1
#endif
#ifndef TL_S4_NUM_MAX_TOKENS
#define TL_S4_NUM_MAX_TOKENS 4096
#endif
#ifndef TL_S4_NUM_TOPK
#define TL_S4_NUM_TOPK 6
#endif
#ifndef TL_S4_HIDDEN
#define TL_S4_HIDDEN 7168
#endif
#ifndef TL_S4_INTERMEDIATE
#define TL_S4_INTERMEDIATE 3072
#endif
#ifndef TL_S4_HAS_RMS_NORM
#define TL_S4_HAS_RMS_NORM 1
#endif
#ifndef TL_S4_LOW_LATENCY
#define TL_S4_LOW_LATENCY 0
#endif

namespace tl_mega_s4 {

// ===========================================================================
// 1. Hardware Constants & Helpers
// ===========================================================================

inline constexpr uint32_t kNumAICores = 32;
inline constexpr uint32_t kNumAIVs = 2 * kNumAICores;
inline constexpr uint32_t kNumLocalityDomains = 2;
inline constexpr uint32_t kNumAICoresPerDomain = kNumAICores / kNumLocalityDomains;

inline constexpr uint32_t L1SizeBytes = 512 * 1024;
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;
inline constexpr uint32_t L0CSizeBytes = 256 * 1024;
inline constexpr uint32_t UBSizeBytes = 256 * 1024;
inline constexpr uint32_t kDataBlockBytes = 32;
inline constexpr uint32_t kDCacheLineBytes = 64;
inline constexpr uint32_t kL2SectorBytes = 128;
inline constexpr uint32_t kNumPipeEvents = 8;

inline constexpr uint32_t FRAC_MN = 16;
inline constexpr uint32_t MX_SF_DIVISOR = 64;
inline constexpr uint32_t BLOCK_M = 256;
inline constexpr uint32_t BLOCK_N = 256;
inline constexpr uint32_t BLOCK_K = 256;
inline constexpr uint32_t STORE_BLOCK_M = 128;

inline constexpr uint32_t kNumCompletionMBlocks = 16;
inline constexpr uint32_t kNumProgressShards = 4;
inline constexpr uint8_t kMetadataPrefixesReady = 1;
inline constexpr uint8_t kMetadataComplete = 2;
inline constexpr uint32_t kNumMaxRanks = 256;
inline constexpr uint32_t kNumMaxExperts = 1024;
inline constexpr uint32_t kNumMaxLocalExperts = 512;
inline constexpr uint64_t kNumBufferAlignmentBytes = 512;
inline constexpr uint32_t kNumDispatchThreads = 512;
inline constexpr uint32_t kNumThreadsPerWarp = 32;

inline constexpr uint32_t kCountArrivalBit = 1u << 24;
inline constexpr uint32_t kCountValueMask = kCountArrivalBit - 1;
inline constexpr uint32_t kRecordArrivalBit = 1u << 31;
inline constexpr uint32_t kNumFastSrcSlotsPerExpert = kNumCompletionMBlocks * BLOCK_M;

// CANN 9.2 write-through-share store mode
inline constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

// Intra-block & inter-core event IDs (matching AscendC mega_moe.hpp 1:1)
inline constexpr uint32_t kCombinePushRetiredID = 13;
inline constexpr uint32_t kPayloadRetiredID = 14;
inline constexpr uint32_t kCleanupReadyID = 4;
inline constexpr uint32_t kNumEpilogueStages = 2;
inline constexpr uint32_t kNumPullStages = 3;
inline constexpr uint32_t kNumCommRowsPerStep = 2;
inline constexpr uint32_t kNumPushStagesMax = 32;
inline constexpr uint32_t kNumPushStagesWithEarlyReduce = 3;
inline constexpr uint32_t kNumReduceStages = 2;
inline constexpr uint32_t kMaxReduceStages = 3;
inline constexpr uint32_t kNumFP4Stages = 4;
inline constexpr uint32_t kNumL1AStages = 3;
inline constexpr uint32_t kNumL1BStages = 3;
inline constexpr uint32_t kNumSFStages = 4;
inline constexpr bool kLowLatency = (TL_S4_LOW_LATENCY != 0);

enum ProgressStage : uint32_t {
    kDispatched = 0,
    kLinear1Ready = 1,
    kLinear2Ready = 2,
    kCombineSent = 3,
    kNumProgressStages = 4
};

enum class BlockPhase : uint32_t {
    kNone = 0,
    kLinear1 = 1,
    kLinear2 = 2,
    kSharedLinear1 = 3,
    kSharedLinear2 = 4,
    kDone = 5
};

template <typename T1, typename T2>
static constexpr __aicore__ __attribute__((always_inline)) auto cdiv(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}

template <typename T1, typename T2>
static constexpr __aicore__ __attribute__((always_inline)) auto aligned(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b * b;
}

namespace simt_util {
template <typename T1, typename T2>
__simt_callee__ __aicore__ constexpr __attribute__((always_inline)) auto cdiv(T1 a, T2 b) -> decltype(a + b) {
    return (a + b - 1) / b;
}
}  // namespace simt_util

#define s4_min(a, b) (((a) < (b)) ? (a) : (b))
#define s4_max(a, b) (((a) > (b)) ? (a) : (b))

// ===========================================================================
// 2. Typed Sync & DMA Helpers
// ===========================================================================

template <pipe_t kSrc, pipe_t kDst>
struct PipeEvent {
    uint32_t base;
};

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void notify(PipeEvent<kSrc, kDst> ev, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i) {
        asc_sync_notify(kSrc, kDst, static_cast<event_t>(ev.base + stage_idx + i));
    }
}

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void wait(PipeEvent<kSrc, kDst> ev, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i) {
        asc_sync_wait(kSrc, kDst, static_cast<event_t>(ev.base + stage_idx + i));
    }
}

template <uint32_t kSubblock>
struct IntraBlockEvent {
    uint32_t base;
};

__aicore__ __forceinline__ void set_intra_block(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    asc_sync_intra_arrive(pipe, ((subblock_id & 1) << 4) | (flag_id & 0xf));
}

__aicore__ __forceinline__ void wait_intra_block_raw(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    if ASC_IS_AIV {
        asc_sync_intra_wait(pipe, flag_id & 0xf);
    } else {
        asc_sync_intra_wait(pipe, ((subblock_id & 1) << 4) | (flag_id & 0xf));
    }
}

template <pipe_t kPipe, uint32_t kSubblock, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void notify_intra(IntraBlockEvent<kSubblock> ev, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i) {
        set_intra_block(kPipe, static_cast<uint8_t>(kSubblock), static_cast<uint8_t>(ev.base + stage_idx + i));
    }
}

template <pipe_t kPipe, uint32_t kSubblock, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void wait_intra(IntraBlockEvent<kSubblock> ev, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i) {
        wait_intra_block_raw(kPipe, static_cast<uint8_t>(kSubblock), static_cast<uint8_t>(ev.base + stage_idx + i));
    }
}

// Pipe & intra-block event constants (exact 1:1 with AscendC)
inline constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};
inline constexpr IntraBlockEvent<0> kMetadataFull{2};
inline constexpr IntraBlockEvent<1> kLinear1Full{0}, kLinear1Empty{0};
inline constexpr IntraBlockEvent<1> kLinear2Full{kNumEpilogueStages}, kLinear2Empty{kNumEpilogueStages};

inline constexpr PipeEvent<PIPE_V, PIPE_S> kMetadataDone{0};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_V> kOffsetsFull{0};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_V> kTopkFull{1};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE2> kTopkEmpty{0};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{0};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{0};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_S> kPeerOffsetsFull{0};

inline constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE2> kReduceInputsEmpty{5};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_V> kOutputRowEmpty{5};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE2> kEarlyReduceReadsDone{4};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};

template <typename elem_t>
struct ub_ptr {
    uintptr_t addr;
    uint64_t shape_m, shape_n;

    constexpr __aicore__ ub_ptr(uint64_t m, uint64_t n, uintptr_t a = 0) : addr(a), shape_m(m), shape_n(n) {}

    template <typename dst_t = elem_t>
    __aicore__ __ubuf__ dst_t* ptr() const {
        return reinterpret_cast<__ubuf__ dst_t*>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_m * shape_n * sizeof(elem_t); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ ub_ptr<elem_t> operator[](uint32_t i) const {
        return ub_ptr<elem_t>(shape_m, shape_n, offset(i));
    }
};

template <typename dtype_t>
__aicore__ inline void copy_ub_to_gm(
    __gm__ dtype_t* dst_ptr,
    __ubuf__ dtype_t* src_ptr,
    uint64_t shape_m,
    uint64_t shape_n,
    uint64_t dst_stride_bytes,
    asc_store_l2_cache_mode l2_ctrl = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint64_t src_stride_bytes = 0) {
    asc_copy_ub2gm_align(
        dst_ptr,
        src_ptr,
        shape_m,
        shape_n * sizeof(dtype_t),
        l2_ctrl,
        dst_stride_bytes,
        src_stride_bytes ? src_stride_bytes : shape_n * sizeof(dtype_t));
}

template <typename dtype_t>
__aicore__ inline void copy_gm_to_ub(
    __ubuf__ dtype_t* dst_ptr,
    __gm__ dtype_t* src_ptr,
    uint64_t shape_m,
    uint64_t shape_n,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    asc_copy_gm2ub_align(
        dst_ptr,
        src_ptr,
        shape_m,
        shape_n * sizeof(dtype_t),
        0,
        0,
        false,
        l2_ctrl,
        src_stride_bytes,
        shape_n * sizeof(dtype_t));
}

template <typename T>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst,
    __gm__ T* src,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM) {
    copy_gm_to_ub(dst.ptr(), src, dst.shape_m, dst.shape_n, src_stride_bytes, l2_ctrl);
}

// ===========================================================================
// 3. Unified Symmetric Workspace Layout (Byte-for-Byte Identical to AscendC)
// ===========================================================================

struct Config {
    uint32_t num_ranks;
    uint32_t num_experts;
    uint32_t num_shared_experts;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_topk;
    uint32_t hidden;
    uint32_t intermediate_hidden;

    uint32_t shared_intermediate_hidden = num_shared_experts * intermediate_hidden;
    uint32_t num_input_sf_pairs = hidden / MX_SF_DIVISOR;

    uint32_t num_src_slots_per_expert = aligned(num_max_tokens_per_rank * num_topk, uint32_t{kL2SectorBytes / sizeof(uint64_t)});
    uint64_t num_src_indices = static_cast<uint64_t>(num_experts) * num_src_slots_per_expert;
    uint32_t num_padded_shared_rows = aligned(num_max_tokens_per_rank, BLOCK_M);

    uint32_t num_max_shared_m_blocks = num_shared_experts > 0 ? cdiv(num_max_tokens_per_rank, BLOCK_M) : 0;
    uint64_t num_full_pool_rows = get_num_max_m_blocks() * BLOCK_M;
    uint64_t num_ring_rows = static_cast<uint64_t>(get_num_ring_blocks()) * BLOCK_M;

    uint64_t src_m_end_ub_stride = aligned(num_ranks, 32 / sizeof(uint32_t));
    uint64_t src_m_end_gm_stride = aligned(src_m_end_ub_stride, kL2SectorBytes / sizeof(uint32_t));

    constexpr __aicore__ uint32_t get_num_linear1_n_blocks() const { return intermediate_hidden / (BLOCK_N / 2); }
    constexpr __aicore__ uint32_t get_num_linear2_n_blocks() const { return hidden / BLOCK_N; }
    constexpr __aicore__ uint32_t get_num_shared_linear1_n_blocks() const { return shared_intermediate_hidden / (BLOCK_N / 2); }

    constexpr __aicore__ uint64_t get_num_max_m_blocks() const {
        const uint64_t normal_blocks = cdiv(static_cast<uint64_t>(num_ranks) * num_max_tokens_per_rank * num_topk, uint64_t{BLOCK_M});
        const uint32_t ll_tokens = num_max_tokens_per_rank < kNumFastSrcSlotsPerExpert ? num_max_tokens_per_rank : kNumFastSrcSlotsPerExpert;
        const uint64_t ll_blocks = cdiv(static_cast<uint64_t>(num_ranks) * ll_tokens * num_topk, uint64_t{BLOCK_M / 2});
        return (normal_blocks > ll_blocks ? normal_blocks : ll_blocks) + num_experts / num_ranks;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_routed_m_blocks(uint32_t n) const {
        return cdiv(n, BLOCK_M);
    }

    constexpr __aicore__ uint32_t get_num_max_progress_blocks() const {
        return num_max_shared_m_blocks + static_cast<uint32_t>(get_num_max_m_blocks());
    }

    constexpr __aicore__ uint32_t get_num_ring_blocks() const {
        const uint32_t num_compute_blocks = 1 + cdiv(kNumAICores, hidden / BLOCK_N) + cdiv(3 * kNumAICores, intermediate_hidden / (BLOCK_N / 2));
        const uint32_t num_ring_blocks = aligned(num_compute_blocks + 2 * kNumCompletionMBlocks, kNumCompletionMBlocks);
        return get_num_max_m_blocks() < num_ring_blocks ? static_cast<uint32_t>(get_num_max_m_blocks()) : num_ring_blocks;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_progress_idx(
        ProgressStage stage, uint32_t progress_slot_idx, uint32_t shard_idx, uint32_t num_max_progress_blocks) const {
        return (stage * num_max_progress_blocks + progress_slot_idx) * kNumProgressShards + shard_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_src_metadata_idx(
        uint32_t local_expert_idx, uint32_t src_rank_idx, uint32_t src_slot_idx, uint32_t num_slots = 0) const {
        const uint64_t src_idx =
            static_cast<uint64_t>(src_rank_idx) * (num_slots ? num_slots : num_src_slots_per_expert) + src_slot_idx;
        return (src_idx / 8 * (num_experts / num_ranks) + local_expert_idx) * 8 + src_idx % 8;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_expert_recv_idx(
        uint32_t src_rank_idx, uint32_t local_expert_idx) const {
        return static_cast<uint64_t>(src_rank_idx) * (kNumMaxExperts / num_ranks) + local_expert_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_combine_m_idx(
        uint64_t slot_idx, uint64_t token_idx) const {
        return slot_idx * num_max_tokens_per_rank + token_idx;
    }

    constexpr __aicore__ uint32_t get_ring_block_idx(uint32_t pool_block_idx) const {
        const uint32_t rb = get_num_ring_blocks();
        return rb == get_num_max_m_blocks() ? pool_block_idx : pool_block_idx % rb;
    }

    constexpr __aicore__ uint64_t get_ring_m_idx(uint32_t pool_block_idx, uint32_t m_idx_in_block = 0) const {
        return static_cast<uint64_t>(get_ring_block_idx(pool_block_idx)) * BLOCK_M + m_idx_in_block;
    }
};

template <typename dtype_t, uint64_t kStrideBytes = sizeof(dtype_t)>
struct Buffer {
    uint64_t offset;

    constexpr __aicore__ Buffer(uint64_t& next_offset, uint64_t num_elements, uint64_t alignment = kStrideBytes)
        : offset(aligned(next_offset, alignment)) {
        next_offset = offset + num_elements * kStrideBytes;
    }

    template <typename view_t = dtype_t, typename base_t>
    constexpr __aicore__ __attribute__((always_inline)) __gm__ view_t* get_ptr(base_t base, uint64_t entry_idx = 0) const {
        const auto address = __builtin_bit_cast(uintptr_t, base) + offset + entry_idx * kStrideBytes;
        return __builtin_bit_cast(__gm__ view_t*, address);
    }
};

struct RetiredState {
    uint64_t epoch, num_experts, metadata_end, reserved;
};

struct Workspace {
    struct FP8Buffer {
        Buffer<uint8_t> data;
        Buffer<int16_t> sf;

        constexpr __aicore__ FP8Buffer(uint64_t& offset, uint64_t num_rows, uint32_t num_cols)
            : data{offset, num_rows * num_cols, kNumBufferAlignmentBytes},
              sf{offset, num_rows * cdiv(num_cols, MX_SF_DIVISOR), kNumBufferAlignmentBytes} {}
    };

    Config config;
    uint32_t num_max_progress_blocks;

    uint64_t next_offset = 0;
    Buffer<uint64_t, kL2SectorBytes> dispatch_epoch{next_offset, 1};
    Buffer<RetiredState, kL2SectorBytes> retired{next_offset, 1};
    Buffer<uint64_t, kL2SectorBytes> combine_ready_prefix{next_offset, kNumMaxRanks};
    Buffer<uint32_t> expert_recv_count{next_offset, kNumMaxExperts};
    Buffer<uint32_t> expert_recv_stats{next_offset, kNumMaxExperts};
    Buffer<uint64_t> fast_src_metadata{next_offset, static_cast<uint64_t>(kNumMaxExperts) * kNumFastSrcSlotsPerExpert, kNumBufferAlignmentBytes};
    Buffer<uint32_t> routed_m_block_count{next_offset, 1, kL2SectorBytes};

    struct {
        Buffer<uint32_t, kL2SectorBytes> blocks;
        Buffer<uint32_t, kL2SectorBytes> num_issued_gemms;
        Buffer<uint8_t, kL2SectorBytes> metadata_ready;
    } progress{
        .blocks = {next_offset, static_cast<uint64_t>(kNumProgressStages) * num_max_progress_blocks * kNumProgressShards},
        .num_issued_gemms = {next_offset, kNumAICores},
        .metadata_ready = {next_offset, kNumAICores},
    };

    Buffer<uint32_t> expert_src_m_end{next_offset, (config.num_experts / config.num_ranks) * config.src_m_end_gm_stride, kNumBufferAlignmentBytes};
    Buffer<uint32_t> expert_src_m_stride{next_offset, config.num_experts / config.num_ranks, kL2SectorBytes};
    Buffer<uint64_t> src_token_metadata{next_offset, config.num_src_indices, kNumBufferAlignmentBytes};
    Buffer<uint32_t> expert_token_topk_idx{next_offset, config.num_src_indices, kNumBufferAlignmentBytes};

    struct {
        FP8Buffer acts;
        Buffer<int64_t> topk_idx;
        Buffer<float> topk_weights;
    } input{
        .acts = {next_offset, config.num_max_tokens_per_rank, config.hidden},
        .topk_idx = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes},
        .topk_weights = {next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes},
    };

    struct {
        FP8Buffer l1_acts;
        Buffer<float> topk_weights;
        Buffer<uint32_t> src_metadata;
        FP8Buffer l2_acts;
        Buffer<bfloat16_t> output;
    } routed{
        .l1_acts = {next_offset, config.num_ring_rows, config.hidden},
        .topk_weights = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .src_metadata = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .l2_acts = {next_offset, config.num_ring_rows, config.intermediate_hidden},
        .output = {next_offset, config.num_ring_rows * config.hidden, kNumBufferAlignmentBytes},
    };

    Buffer<bfloat16_t> combine_input{
        next_offset,
        static_cast<uint64_t>(config.num_topk + (config.num_shared_experts > 0)) * config.num_max_tokens_per_rank * config.hidden,
        kNumBufferAlignmentBytes};

    FP8Buffer shared_l2_acts{next_offset, config.num_shared_experts > 0 ? config.num_padded_shared_rows : 0, config.shared_intermediate_hidden};

    Buffer<uint32_t> token_dst_metadata{
        next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes};

    uint64_t num_aligned_bytes = aligned(next_offset, uint64_t{2 * 1024 * 1024});

    constexpr __aicore__ Workspace(Config cfg)
        : config(cfg), num_max_progress_blocks(cfg.get_num_max_progress_blocks()) {}
};

inline constexpr Workspace kWs{
    Config{
        TL_S4_NUM_RANKS,
        TL_S4_NUM_EXPERTS,
        TL_S4_NUM_SHARED_EXPERTS,
        TL_S4_NUM_MAX_TOKENS,
        TL_S4_NUM_TOPK,
        TL_S4_HIDDEN,
        TL_S4_INTERMEDIATE}};

inline constexpr bool kHasRMSNorm = (TL_S4_HAS_RMS_NORM != 0);
inline constexpr bool kHasSharedExperts = (kWs.config.num_shared_experts > 0);
inline constexpr uint32_t kNumCombineInputs = kWs.config.num_topk + (kHasSharedExperts ? 1u : 0u);

template <typename ptr_t, typename offset_ptr_t>
constexpr __aicore__ __attribute__((always_inline)) ptr_t sym_map(ptr_t ptr, uint32_t dst_rank_idx, offset_ptr_t offsets) {
    const uint64_t address = __builtin_bit_cast(uint64_t, ptr) + offsets[dst_rank_idx];
    return __builtin_bit_cast(ptr_t, address);
}

// ===========================================================================
// 4. Progress Polling & Timeout Helpers
// ===========================================================================

__aicore__ __forceinline__ void backoff(uint64_t cycles = 64u) {
    const auto until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

template <typename pred_t, typename print_timeout_t>
__aicore__ __forceinline__ void wait_until(const pred_t& pred, const print_timeout_t& print_timeout) {
    constexpr uint64_t kNumTimeoutCycles = 60ull * 1000000000ull;
    const auto start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
    while (!pred()) {
        if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kNumTimeoutCycles) {
            print_timeout();
            trap();
        }
    }
}

__aicore__ inline void print_local_timeout(uint32_t rank_idx) {
    __asc_aicore::printf("TL MegaMoE S4 local wait timeout: rank=%u core=%u\n", rank_idx, static_cast<uint32_t>(block_idx));
}

__aicore__ inline void print_peer_timeout(uint32_t rank_idx, uint32_t aiv_idx, uint32_t peer_idx, uint64_t prefix, bool wait_done) {
    __asc_aicore::printf("TL MegaMoE S4 peer wait timeout: rank=%u aiv=%u peer=%u prefix=0x%llx wait_done=%u\n",
                         rank_idx, aiv_idx, peer_idx, prefix, static_cast<uint32_t>(wait_done));
}

__aicore__ inline bool is_block_ready(
    __gm__ uint8_t* buffer, ProgressStage stage, uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    uint32_t completed = 0;
    #pragma unroll
    for (uint32_t shard_idx = 0; shard_idx < kNumProgressShards; ++shard_idx) {
        completed += asc_load_dev(kWs.progress.blocks.get_ptr<uint8_t>(
            buffer, kWs.config.get_progress_idx(stage, progress_slot_idx, shard_idx, kWs.num_max_progress_blocks)));
    }
    return completed >= num_expected_completions;
}

__aicore__ inline void wait_for_block(
    __gm__ uint8_t* buffer, uint32_t rank_idx, ProgressStage stage, uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    wait_until([&]() __aicore__ {
        if (is_block_ready(buffer, stage, progress_slot_idx, num_expected_completions)) {
            return true;
        }
        backoff();
        return false;
    }, [&]() __aicore__ { print_local_timeout(rank_idx); });
}

// ===========================================================================
// 5. SIMT VF Metadata Builder (512 threads, Zero Host Prep)
// ===========================================================================

__simt_callee__ __aicore__ constexpr uint32_t get_src_m_stride(uint32_t num_tokens, uint32_t num_src_ranks) {
    if (num_src_ranks <= 1) {
        return 1;
    }
    for (uint32_t stride = simt_util::cdiv(num_tokens, num_src_ranks);; ++stride) {
        uint32_t a = stride, b = num_tokens;
        while (b != 0) {
            const uint32_t rem = a % b;
            a = b;
            b = rem;
        }
        if (a == 1) {
            return stride;
        }
    }
}

#define TL_S4_SIMT_WAIT_UNTIL(predicate, print_timeout) do { \
    const uint64_t wait_start_cycle = clock64(); \
    while (!(predicate)) { \
        if (static_cast<uint64_t>(clock64()) - wait_start_cycle >= 60ull * 1650000000ull) { \
            print_timeout; \
            __trap(); \
        } \
    } \
} while (false)

__simt_vf__ __aicore__ __launch_bounds__(kNumDispatchThreads)
void build_metadata_vf(
    __gm__ uint8_t* buffer,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    __ubuf__ const int64_t* ub_offsets,
    __gm__ int32_t* cumulative_local_expert_recv_stats) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kNumExpertsPerRank = kConfig.num_experts / kConfig.num_ranks;
    constexpr uint32_t kNumCountsPerSector = kL2SectorBytes / sizeof(uint32_t);
    const uint32_t num_metadata_cores = s4_min(
        s4_max(kConfig.num_ranks, simt_util::cdiv(kConfig.num_experts, kNumCountsPerSector)), kNumAICores);
    const uint32_t thread_idx = threadIdx.x;

    if (core_idx < num_metadata_cores) {
        uint64_t next_epoch = 0;
        const uint32_t expert_begin = core_idx * kConfig.num_experts / num_metadata_cores;
        const uint32_t expert_end = (core_idx + 1) * kConfig.num_experts / num_metadata_cores;
        const auto expert_token_topk_idx = kWs.expert_token_topk_idx.get_ptr(buffer);
        __ubuf__ uint32_t ub_expert_send_count[kConfig.num_experts];

        for (uint32_t expert_idx = expert_begin + thread_idx; expert_idx < expert_end; expert_idx += kNumDispatchThreads) {
            ub_expert_send_count[expert_idx] = 0;
        }
        asc_syncthreads();

        const uint32_t dst_rank_begin = expert_begin / kNumExpertsPerRank;
        const uint32_t dst_rank_end = simt_util::cdiv(expert_end, kNumExpertsPerRank);
        if (thread_idx < kNumThreadsPerWarp) {
            const auto previous = __builtin_bit_cast(
                RetiredState, asc_ldcg(reinterpret_cast<__gm__ ulong4*>(kWs.retired.get_ptr(buffer))));
            next_epoch = previous.epoch + 1;
            const bool metadata_reusable =
                previous.num_experts == kConfig.num_experts &&
                kWs.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t) <= previous.metadata_end;
            for (uint32_t peer_idx = dst_rank_begin + thread_idx; !metadata_reusable && peer_idx < dst_rank_end;
                 peer_idx += kNumThreadsPerWarp) {
                const auto peer_base = sym_map(buffer, peer_idx, ub_offsets);
                const auto peer_epoch_ptr =
                    reinterpret_cast<__gm__ volatile uint64_t*>(&kWs.retired.get_ptr(peer_base)->epoch);
                TL_S4_SIMT_WAIT_UNTIL(
                    *peer_epoch_ptr >= next_epoch - 1,
                    __asc_simt_vf::printf("TL MegaMoE S4 prior retirement timeout: rank=%u core=%u peer=%u\n",
                                          rank_idx, core_idx, peer_idx));
            }
        } else {
            for (uint32_t token_topk_idx = thread_idx - kNumThreadsPerWarp;
                 token_topk_idx < num_tokens * kConfig.num_topk;
                 token_topk_idx += kNumDispatchThreads - kNumThreadsPerWarp) {
                const auto expert_idx = *kWs.input.topk_idx.get_ptr<uint32_t>(buffer, token_topk_idx);
                if (core_idx == 0) {
                    *kWs.token_dst_metadata.get_ptr(buffer, token_topk_idx) =
                        expert_idx == ~uint32_t{0} ? ~uint32_t{0}
                                                   : ((expert_idx / kNumExpertsPerRank) << 24) | 0x00ffffffu;
                }
                if (expert_idx < expert_begin || expert_idx >= expert_end) {
                    continue;
                }
                const uint32_t slot_idx = asc_atomic_add(ub_expert_send_count + expert_idx, 1u);
                expert_token_topk_idx[static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert + slot_idx] =
                    token_topk_idx;
            }
        }
        asc_threadfence();
        asc_syncthreads();
        if (core_idx == 0 && thread_idx == 0) {
            *kWs.dispatch_epoch.get_ptr(buffer) = next_epoch;
            if constexpr (!kLowLatency) {
                asc_threadfence();
            }
        }
        const auto send_counts = [&]() __aicore__ __simt_callee__ {
            for (uint32_t expert_idx = expert_begin + thread_idx; expert_idx < expert_end;
                 expert_idx += kNumDispatchThreads) {
                const auto remote_base = sym_map(buffer, expert_idx / kNumExpertsPerRank, ub_offsets);
                asc_stcg(
                    kWs.expert_recv_count.get_ptr(
                        remote_base, kConfig.get_expert_recv_idx(rank_idx, expert_idx % kNumExpertsPerRank)),
                    kCountArrivalBit | ub_expert_send_count[expert_idx]);
            }
        };
        if constexpr (kLowLatency) {
            send_counts();
        }

        constexpr uint32_t kNumWarps = kNumDispatchThreads / kNumThreadsPerWarp;
        const uint32_t lane_idx = thread_idx % kNumThreadsPerWarp;
        for (uint32_t expert_idx = expert_begin + thread_idx / kNumThreadsPerWarp;
             expert_idx < expert_end; expert_idx += kNumWarps) {
            const uint32_t num_send_tokens = ub_expert_send_count[expert_idx];
            const uint32_t dst_rank_idx = expert_idx / kNumExpertsPerRank;
            const uint32_t local_expert_idx = expert_idx % kNumExpertsPerRank;
            const auto remote_base = sym_map(buffer, dst_rank_idx, ub_offsets);
            const auto token_topk_idx_ptr =
                expert_token_topk_idx + static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert;
            for (uint32_t slot_idx = lane_idx; slot_idx < num_send_tokens; slot_idx += kNumThreadsPerWarp) {
                const uint32_t token_topk_idx = token_topk_idx_ptr[slot_idx];
                const uint32_t weight_bits = *kWs.input.topk_weights.get_ptr<uint32_t>(buffer, token_topk_idx);
                asc_stcg(
                    (kLowLatency ? kWs.fast_src_metadata : kWs.src_token_metadata)
                        .get_ptr(remote_base,
                                 kConfig.get_src_metadata_idx(
                                     local_expert_idx, rank_idx, slot_idx, kLowLatency ? kNumFastSrcSlotsPerExpert : 0)),
                    (static_cast<uint64_t>(weight_bits) << 32) | (kLowLatency ? kRecordArrivalBit : 0u) | token_topk_idx);
            }
        }
        if constexpr (!kLowLatency) {
            if (core_idx != 0 && thread_idx == 0) {
                TL_S4_SIMT_WAIT_UNTIL(
                    *reinterpret_cast<__gm__ volatile uint64_t*>(kWs.dispatch_epoch.get_ptr(buffer)) >= next_epoch,
                    __asc_simt_vf::printf("TL MegaMoE S4 epoch timeout: rank=%u core=%u\n", rank_idx, core_idx));
            }
            asc_threadfence();
            asc_syncthreads();
            send_counts();
        }
    }

    uint32_t num_contributed_m_blocks = 0;
    for (uint32_t local_expert_idx = core_idx;
         thread_idx < kNumThreadsPerWarp && local_expert_idx < kNumExpertsPerRank;
         local_expert_idx += kNumAICores) {
        const auto src_m_end_ptr = kWs.expert_src_m_end.get_ptr(buffer, local_expert_idx * kConfig.src_m_end_gm_stride);
        uint32_t carry = 0, num_src_ranks = 0;
        for (uint32_t src_rank_begin = 0; src_rank_begin < kConfig.num_ranks; src_rank_begin += kNumThreadsPerWarp) {
            const uint32_t src_rank_idx = src_rank_begin + thread_idx;
            uint32_t prefix = 0;
            if (src_rank_idx < kConfig.num_ranks) {
                const auto recv_count_ptr = reinterpret_cast<__gm__ volatile uint32_t*>(
                    kWs.expert_recv_count.get_ptr(buffer, kConfig.get_expert_recv_idx(src_rank_idx, local_expert_idx)));
                TL_S4_SIMT_WAIT_UNTIL(
                    (prefix = *recv_count_ptr) != 0,
                    __asc_simt_vf::printf("TL MegaMoE S4 source count timeout: core=%u expert=%u src=%u\n",
                                          core_idx, local_expert_idx, src_rank_idx));
                *recv_count_ptr = 0;
                prefix &= kCountValueMask;
                *kWs.expert_recv_stats.get_ptr(buffer, src_rank_idx * kNumExpertsPerRank + local_expert_idx) = prefix;
            }
            num_src_ranks += asc_reduce_add(static_cast<uint32_t>(prefix != 0));
            #pragma unroll
            for (uint32_t lane_offset = 1; lane_offset < kNumThreadsPerWarp; lane_offset *= 2) {
                const uint32_t prev = asc_shfl_up(prefix, lane_offset);
                if (thread_idx >= lane_offset) {
                    prefix += prev;
                }
            }
            prefix += carry;
            carry = asc_shfl(prefix, kNumThreadsPerWarp - 1);
            if (src_rank_idx < kConfig.num_ranks) {
                src_m_end_ptr[src_rank_idx] = prefix;
            }
        }
        if (thread_idx == 0) {
            *kWs.expert_src_m_stride.get_ptr(buffer, local_expert_idx) = get_src_m_stride(carry, num_src_ranks);
            if (cumulative_local_expert_recv_stats != nullptr) {
                asc_atomic_add(cumulative_local_expert_recv_stats + local_expert_idx, static_cast<int32_t>(carry));
            }
            num_contributed_m_blocks += kConfig.get_routed_m_blocks(carry);
        }
    }
    if (thread_idx < kNumThreadsPerWarp && core_idx < kNumExpertsPerRank) {
        asc_threadfence();
        if (thread_idx == 0) {
            asc_stcg(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), kMetadataPrefixesReady);
            asc_atomic_add(kWs.routed_m_block_count.get_ptr(buffer), kCountArrivalBit + num_contributed_m_blocks);
        }
    }
    if (thread_idx == 0) {
        const auto routed_m_block_count_ptr =
            reinterpret_cast<__gm__ volatile uint32_t*>(kWs.routed_m_block_count.get_ptr(buffer));
        uint32_t packed_count;
        TL_S4_SIMT_WAIT_UNTIL(
            ((packed_count = *routed_m_block_count_ptr) & ~kCountValueMask) ==
                s4_min(kNumExpertsPerRank, kNumAICores) * kCountArrivalBit,
            __asc_simt_vf::printf("TL MegaMoE S4 metadata count timeout: rank=%u core=%u packed=0x%x\n",
                                  rank_idx, core_idx, packed_count));
    }

    if constexpr (!kLowLatency) {
        asc_syncthreads();
        alignas(32) __ubuf__ uint32_t ub_expert_src_m_end[kNumExpertsPerRank * kConfig.src_m_end_ub_stride];
        for (uint32_t word_idx = threadIdx.x; word_idx < kNumExpertsPerRank * kConfig.src_m_end_ub_stride;
             word_idx += kNumDispatchThreads) {
            ub_expert_src_m_end[word_idx] = asc_ldcg(kWs.expert_src_m_end.get_ptr(
                buffer,
                word_idx / kConfig.src_m_end_ub_stride * kConfig.src_m_end_gm_stride +
                    word_idx % kConfig.src_m_end_ub_stride));
        }
        asc_syncthreads();
        uint32_t pool_block_begin = 0;
        for (uint32_t local_expert_idx = 0; local_expert_idx < kNumExpertsPerRank; ++local_expert_idx) {
            const auto ub_src_m_end = ub_expert_src_m_end + local_expert_idx * kConfig.src_m_end_ub_stride;
            const uint32_t num_expert_tokens = ub_src_m_end[kConfig.num_ranks - 1];
            if (num_expert_tokens == 0) {
                continue;
            }
            const uint32_t src_m_stride = asc_ldcg(kWs.expert_src_m_stride.get_ptr(buffer, local_expert_idx));
            const uint32_t num_expert_m_blocks = simt_util::cdiv(num_expert_tokens, BLOCK_M);
            const uint32_t num_m_fracs = simt_util::cdiv(num_expert_tokens, FRAC_MN);
            const uint32_t num_m_fracs_per_block = num_m_fracs / num_expert_m_blocks;
            const uint32_t num_larger_m_blocks = num_m_fracs % num_expert_m_blocks;
            for (uint32_t m_idx = threadIdx.x * kNumAICores + core_idx; m_idx < num_expert_tokens;
                 m_idx += kNumDispatchThreads * kNumAICores) {
                const uint32_t m_frac_idx = m_idx / FRAC_MN;
                const uint32_t expert_m_block_idx =
                    m_frac_idx < num_larger_m_blocks * (num_m_fracs_per_block + 1)
                        ? m_frac_idx / (num_m_fracs_per_block + 1)
                        : (m_frac_idx - num_larger_m_blocks) / num_m_fracs_per_block;
                const uint32_t src_m_idx = static_cast<uint64_t>(m_idx) * src_m_stride % num_expert_tokens;
                uint32_t src_rank_idx = 0;
                while (src_m_idx >= ub_src_m_end[src_rank_idx]) {
                    ++src_rank_idx;
                }
                const uint32_t src_slot_idx = src_m_idx - (src_rank_idx ? ub_src_m_end[src_rank_idx - 1] : 0);
                const uint64_t token_metadata = *kWs.src_token_metadata.get_ptr(
                    buffer, kConfig.get_src_metadata_idx(local_expert_idx, src_rank_idx, src_slot_idx));
                const auto src_base = sym_map(buffer, src_rank_idx, ub_offsets);
                *kWs.token_dst_metadata.get_ptr(src_base, static_cast<uint32_t>(token_metadata)) =
                    (rank_idx << 24) | (pool_block_begin + expert_m_block_idx);
            }
            pool_block_begin += num_expert_m_blocks;
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

#undef TL_S4_SIMT_WAIT_UNTIL

// ===========================================================================
// 6. Scheduler (1:1 with scheduler_mega_moe.hpp)
// ===========================================================================

struct LinearTaskState {
    uint32_t task_base[4]{0, 0, 0, 0};
};

struct ExpertCursor {
    uint32_t pool_block_end = 0;
    uint32_t local_expert_idx = ~uint32_t{0};
    uint32_t num_expert_tokens = 0;
    uint32_t num_expert_m_blocks = 0;

    __aicore__ uint32_t advance_to(
        __gm__ uint8_t* buffer, uint32_t pool_block_idx, uint32_t* expert_m_begin = nullptr, bool check_metadata = false) {
        constexpr auto& kConfig = kWs.config;
        constexpr uint32_t kNumLocalExperts = kConfig.num_experts / kConfig.num_ranks;
        while (pool_block_idx >= pool_block_end) {
            const uint32_t next_expert = local_expert_idx + 1u;
            if (check_metadata && (next_expert >= kNumLocalExperts ||
                                   asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, next_expert % kNumAICores)) == 0)) {
                return 0;
            }
            if (check_metadata) {
                asc_sync_data_barrier(DSB_DDR);
            }
            local_expert_idx = next_expert;
            const auto src_m_end_ptr = kWs.expert_src_m_end.get_ptr(buffer, local_expert_idx * kConfig.src_m_end_gm_stride);
            num_expert_tokens = asc_load_dev(src_m_end_ptr + kConfig.num_ranks - 1) & kCountValueMask;
            num_expert_m_blocks = kConfig.get_routed_m_blocks(num_expert_tokens);
            pool_block_end += num_expert_m_blocks;
        }
        const uint32_t expert_m_block_idx = pool_block_idx + num_expert_m_blocks - pool_block_end;
        const uint32_t num_m_fracs = cdiv(num_expert_tokens, FRAC_MN);
        const uint32_t num_m_fracs_per_block = num_m_fracs / num_expert_m_blocks;
        const uint32_t num_larger_m_blocks = num_m_fracs % num_expert_m_blocks;

        const uint32_t m_begin =
            (expert_m_block_idx * num_m_fracs_per_block + s4_min(expert_m_block_idx, num_larger_m_blocks)) * FRAC_MN;
        if (expert_m_begin != nullptr) {
            *expert_m_begin = m_begin;
        }
        const uint32_t aligned_valid_m =
            (num_m_fracs_per_block + (expert_m_block_idx < num_larger_m_blocks ? 1u : 0u)) * FRAC_MN;
        return s4_min(aligned_valid_m, num_expert_tokens - m_begin);
    }
};

template <bool kSkipShared = false>
__aicore__ inline uint32_t take_linear_task(
    uint32_t num_shared_tokens,
    uint32_t num_routed_m_blocks,
    LinearTaskState& state,
    uint32_t core_idx,
    BlockPhase& block_phase,
    bool metadata_ready = true) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t num_local_n_blocks[4]{
        kConfig.get_num_linear1_n_blocks() / kNumLocalityDomains,
        kConfig.get_num_linear2_n_blocks() / kNumLocalityDomains,
        kConfig.get_num_shared_linear1_n_blocks() / kNumLocalityDomains,
        kConfig.get_num_linear2_n_blocks() / kNumLocalityDomains};
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? cdiv(num_shared_tokens, BLOCK_M) : 0;
    const uint32_t num_tasks[4]{
        num_routed_m_blocks * num_local_n_blocks[0],
        num_routed_m_blocks * num_local_n_blocks[1],
        num_shared_m_blocks * num_local_n_blocks[2],
        num_shared_m_blocks * num_local_n_blocks[3]};
    const uint32_t num_l1_tasks = num_tasks[0];
    const uint32_t num_l2_tasks = num_tasks[1];
    const uint32_t num_shared_l1_tasks = num_tasks[2];
    const uint32_t num_shared_l2_tasks = num_tasks[3];
    uint32_t& l1_base = state.task_base[0];
    uint32_t& l2_base = state.task_base[1];
    uint32_t& shared_l1_base = state.task_base[2];
    uint32_t& shared_l2_base = state.task_base[3];
    const uint32_t domain_idx = core_idx / kNumAICoresPerDomain;
    const uint32_t local_core_idx = core_idx % kNumAICoresPerDomain;

    while (true) {
        BlockPhase phase;
        if (!kSkipShared && shared_l1_base < num_shared_l1_tasks) {
            phase = BlockPhase::kSharedLinear1;
        } else if (!kSkipShared && metadata_ready && shared_l2_base < num_shared_l2_tasks &&
                   (!kLowLatency || (l1_base >= num_l1_tasks && l2_base >= num_l2_tasks))) {
            phase = BlockPhase::kSharedLinear2;
        } else {
            block_phase = metadata_ready ? BlockPhase::kDone : BlockPhase::kNone;
            if (!metadata_ready || (l1_base >= num_l1_tasks && l2_base >= num_l2_tasks)) {
                return ~uint32_t{0};
            }
            bool is_linear1 = l2_base >= num_l2_tasks;
            if (!is_linear1 && l1_base < num_l1_tasks) {
                const uint32_t required_linear1_task_end =
                    cdiv(s4_min(l2_base + kNumAICoresPerDomain, num_l2_tasks), num_local_n_blocks[1]) * num_local_n_blocks[0];
                is_linear1 = l1_base < required_linear1_task_end + (kLowLatency ? 2u * num_local_n_blocks[0] : kNumAICoresPerDomain);
            }
            phase = is_linear1 ? BlockPhase::kLinear1 : BlockPhase::kLinear2;
        }

        const uint32_t phase_offsets[4]{
            num_shared_l1_tasks,
            num_shared_l1_tasks + num_l1_tasks,
            0,
            num_shared_l1_tasks + num_l1_tasks + num_l2_tasks};
        const uint32_t phase_idx = static_cast<uint32_t>(phase) - 1;
        const uint32_t local_task_idx =
            state.task_base[phase_idx] +
            (local_core_idx + kNumAICoresPerDomain - phase_offsets[phase_idx] % kNumAICoresPerDomain) % kNumAICoresPerDomain;
        state.task_base[phase_idx] += kNumAICoresPerDomain;
        if (local_task_idx < num_tasks[phase_idx]) {
            block_phase = phase;
            const uint32_t local_n = num_local_n_blocks[phase_idx];
            const uint32_t pool_block_idx = local_task_idx / local_n;
            const uint32_t n_block_idx = domain_idx * local_n + local_task_idx % local_n;
            return pool_block_idx * (local_n * kNumLocalityDomains) + n_block_idx;
        }
    }
}

// ===========================================================================
// 7. Streaming Combine Reduce + RMSNorm SIMD VFs & State Machine
// ===========================================================================

__simd_callee__ inline void load_bf16_as_float(vector_float& value, __ubuf__ bfloat16_t* ptr) {
    asc_loadalign_unpack(reinterpret_cast<vector_bfloat16_t&>(value), ptr);
    asc_bfloat162float(value, reinterpret_cast<vector_bfloat16_t&>(value), asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
}

template <bool kRMSNorm>
__simd_vf__ inline void vf_combine_reduce(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ bfloat16_t* output,
    uint32_t num_inputs,
    uint32_t num_channels,
    __ubuf__ float* row_square_sum,
    bool is_first_chunk) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto output_ptr = output;

    vector_float square_sum;
    if constexpr (kRMSNorm) {
        if (is_first_chunk) {
            asc_duplicate_scalar(square_sum, 0.0f);
        } else {
            asc_loadalign(square_sum, row_square_sum);
        }
    }

    for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
        auto input_ptr = inputs + channel_idx;
        for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
            vector_bfloat16_t value;
            vector_float value0, value1;
            asc_loadalign_postupdate(value, input_ptr, num_channels);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0),
                      reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
            asc_add(sum0, sum0, value0, mask_b32);
            asc_add(sum1, sum1, value1, mask_b32);
        }
        vector_bfloat16_t output0, output1;
        asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output0), mask_b32);
        output_ptr += kNumChannelsPerVector / 2;
        asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output1), mask_b32);
        output_ptr += kNumChannelsPerVector / 2;
        if constexpr (kRMSNorm) {
            asc_bfloat162float(sum0, output0, mask_b16, ASC_POSITION_EVEN);
            asc_bfloat162float(sum1, output1, mask_b16, ASC_POSITION_EVEN);
            asc_mul(sum0, sum0, sum0, mask_b32);
            asc_add(square_sum, square_sum, sum0, mask_b32);
            asc_mul(sum1, sum1, sum1, mask_b32);
            asc_add(square_sum, square_sum, sum1, mask_b32);
        }
    }
    if constexpr (kRMSNorm) {
        asc_storealign(row_square_sum, square_sum, mask_b32);
    }
}

template <uint32_t kHidden>
__simd_vf__ inline void vf_rms_norm(
    __ubuf__ bfloat16_t* row,
    __ubuf__ bfloat16_t* weight,
    float rms_eps,
    __ubuf__ float* row_square_sum) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_float) / sizeof(float);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float inv_rms, value, weight_value, one;
    asc_loadalign(inv_rms, row_square_sum);
    asc_reduce_sum(inv_rms, inv_rms, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / kHidden, mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    for (uint32_t channel_idx = 0; channel_idx < kHidden; channel_idx += kNumChannelsPerVector) {
        load_bf16_as_float(value, row + channel_idx);
        load_bf16_as_float(weight_value, weight + channel_idx);
        asc_mul(value, value, inv_rms, mask_b32);
        asc_mul(value, value, weight_value, mask_b32);
        vector_bfloat16_t packed;
        asc_float2bfloat16_rn(packed, value, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + channel_idx), reinterpret_cast<vector_float&>(packed), mask_b32);
    }
}

struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = 32;
    uint32_t token_idx = 0;
    uint32_t channel_idx = 0;
    uint32_t stage_idx = 0;
    uint32_t num_remaining_tokens = 0;
    uint32_t shared_output_ready = 0;
    uint32_t blocking_rank_idx = 0;
    uint64_t combine_ready_prefix[kWs.config.num_ranks]{};
    uint32_t reduced_token_mask[cdiv(kWs.config.num_max_tokens_per_rank, kNumAIVs * kNumBitsPerWord)]{};
};

template <bool kFinalCombine = false>
__aicore__ constexpr ub_ptr<bfloat16_t> make_reduce_buffer(uint32_t addr = 0, uint32_t end_addr = UBSizeBytes) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kReservedBytes = kHasRMSNorm ? (1u + (kFinalCombine ? 1u : 0u)) * kConfig.hidden * sizeof(bfloat16_t) + sizeof(vector_float) : 0u;
    const uint32_t num_available_bytes = addr + kReservedBytes <= end_addr ? end_addr - addr - kReservedBytes : 0;
    const uint32_t num_channels =
        num_available_bytes / (kNumReduceStages * kNumCombineInputs * sizeof(bfloat16_t)) / kNumChannelsPerVector * kNumChannelsPerVector;
    return ub_ptr<bfloat16_t>(kNumCombineInputs, kConfig.hidden < num_channels ? kConfig.hidden : num_channels, addr);
}

__aicore__ constexpr uint32_t final_reduce_stages() {
    constexpr uint32_t kEnd = UBSizeBytes - kDataBlockBytes;
    constexpr uint32_t kFit = kEnd / make_reduce_buffer<true>(0, kEnd).size_per_stage();
    return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
}

template <bool kFinalCombine = false, uint32_t kPreloadStages = 0, typename slot_t = void>
__aicore__ inline bool advance_combine_reduce(
    __gm__ uint8_t* buffer,
    __gm__ bfloat16_t* output,
    uint32_t num_tokens,
    CombineReduceState& state,
    const ub_ptr<bfloat16_t>& ub_reduce_inputs,
    float rms_eps,
    __gm__ bfloat16_t* rms_weight,
    uint32_t num_steps,
    slot_t* slots = nullptr) {
    constexpr auto& kConfig = kWs.config;
    constexpr ub_ptr<bfloat16_t> ub_output_row(1, kConfig.hidden, UBSizeBytes - kConfig.hidden * sizeof(bfloat16_t));
    constexpr ub_ptr<float> ub_square_sum(1, sizeof(vector_float) / sizeof(float), ub_output_row.addr - sizeof(vector_float));
    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWs.combine_input.get_ptr(buffer);
    auto& stage_idx = state.stage_idx;

    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels) __aicore__ {
        notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        const auto ub_inputs = ub_reduce_inputs[reduce_stage_idx].ptr();
        __ubuf__ bfloat16_t* ub_output = kHasRMSNorm ? (ub_output_row.ptr() + channel_base) : ub_inputs;
        wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        if constexpr (kHasRMSNorm) {
            if (channel_base == 0) {
                wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
            }
        }
        vf_combine_reduce<kHasRMSNorm>(ub_inputs, ub_output, num_inputs, num_channels, ub_square_sum.ptr(), channel_base == 0);
        const auto output_row = output + static_cast<uint64_t>(token_idx) * kConfig.hidden;
        if constexpr (kHasRMSNorm) {
            notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, reduce_stage_idx);
            if (channel_base + num_channels != kConfig.hidden) {
                return;
            }
            const uint32_t weight_addr =
                kFinalCombine ? static_cast<uint32_t>(ub_square_sum.addr - kConfig.hidden * sizeof(bfloat16_t))
                              : static_cast<uint32_t>(ub_reduce_inputs.addr);
            const ub_ptr<bfloat16_t> ub_weight(1, kConfig.hidden, weight_addr);
            if constexpr (!kFinalCombine) {
                wait<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
                copy_gm_to_ub(ub_weight, rms_weight, kConfig.hidden * sizeof(bfloat16_t));
                notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
            }
            vf_rms_norm<kConfig.hidden>(ub_output_row.ptr(), ub_weight.ptr(), rms_eps, ub_square_sum.ptr());
            if constexpr (!kFinalCombine) {
                notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
            }
        }
        notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        copy_ub_to_gm(
            output_row + (kHasRMSNorm ? 0 : channel_base),
            kHasRMSNorm ? ub_output_row.ptr() : ub_output,
            1,
            kHasRMSNorm ? kConfig.hidden : num_channels,
            (kHasRMSNorm ? kConfig.hidden : num_channels) * sizeof(bfloat16_t),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        if constexpr (kHasRMSNorm) {
            notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
        } else {
            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, reduce_stage_idx);
        }
    };

    const auto is_route_ready = [&](uint32_t dst_metadata) __aicore__ {
        const uint32_t dst_rank_idx = dst_metadata >> 24;
        const uint32_t dst_m_block_idx = dst_metadata & 0x00ffffffu;
        auto& ready_prefix = state.combine_ready_prefix[dst_rank_idx];
        if (dst_m_block_idx >= ready_prefix) {
            ready_prefix = asc_load_dev(kWs.combine_ready_prefix.get_ptr(buffer, dst_rank_idx));
        }
        if (dst_m_block_idx < ready_prefix) {
            return true;
        }
        state.blocking_rank_idx = dst_rank_idx;
        return false;
    };

    if (kHasSharedExperts && state.num_remaining_tokens > 0 && !state.shared_output_ready) {
        state.shared_output_ready = is_block_ready(
            buffer, kLinear2Ready, 0,
            s4_min(cdiv(num_tokens, BLOCK_M) * kConfig.get_num_linear2_n_blocks(), kNumAICores)) ? 1u : 0u;
    }

    if constexpr (kPreloadStages > 0) {
        static_assert(kNumCombineInputs < 32, "Preload bitmask requires fewer than 32 inputs");
        for (bool emitted = true; emitted && state.num_remaining_tokens > 0;) {
            emitted = false;
            #pragma unroll
            for (uint32_t s = 0; s < kPreloadStages; ++s) {
                auto& slot = slots[s];
                if (slot.tok == ~uint32_t{0} && state.token_idx < num_tokens) {
                    wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    uint32_t valid = uint32_t{kHasSharedExperts ? 1u : 0u} << kConfig.num_topk;
                    for (uint32_t i = 0; i < kConfig.num_topk; ++i) {
                        if ((slot.meta[i] = asc_load_dev(
                                 kWs.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk + i))) !=
                            ~uint32_t{0}) {
                            valid |= 1u << i;
                        }
                    }
                    slot.tok = state.token_idx;
                    slot.valid = valid;
                    slot.pending = valid;
                    state.token_idx += kNumAIVs;
                }
                for (uint32_t i = kNumCombineInputs; slot.pending && i-- > 0;) {
                    if ((slot.pending & (1u << i)) &&
                        (i == kConfig.num_topk ? (state.shared_output_ready != 0) : is_route_ready(slot.meta[i]))) {
                        copy_gm_to_ub(
                            ub_reduce_inputs[s].ptr() +
                                static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kConfig.hidden,
                            combine_input + kConfig.get_combine_m_idx(i, slot.tok) * kConfig.hidden,
                            1, kConfig.hidden, kConfig.hidden * sizeof(bfloat16_t),
                            asc_load_l2_cache_mode::NOTALLOC_DROP);
                        slot.pending &= ~(1u << i);
                    }
                }
                if (slot.tok != ~uint32_t{0} && slot.pending == 0) {
                    emit_chunk(s, slot.tok, 0, static_cast<uint32_t>(asc_popc(slot.valid)), kConfig.hidden);
                    slot.tok = ~uint32_t{0};
                    --state.num_remaining_tokens;
                    emitted = true;
                }
            }
        }
        return state.num_remaining_tokens == 0;
    }

    if (kHasSharedExperts && state.num_remaining_tokens > 0 && !state.shared_output_ready) {
        return false;
    }

    while (state.num_remaining_tokens > 0) {
        const uint32_t token_idx = state.token_idx;
        const uint32_t next_token_idx = token_idx + kNumAIVs < num_tokens ? token_idx + kNumAIVs : token_idx % kNumAIVs;
        const uint32_t word_idx = token_idx / (kNumAIVs * CombineReduceState::kNumBitsPerWord);
        const uint32_t token_bit = 1u << (token_idx / kNumAIVs % CombineReduceState::kNumBitsPerWord);

        const uint32_t completed_mask = state.reduced_token_mask[word_idx];
        if (completed_mask & token_bit) {
            const uint32_t next_bit_idx = asc_ffz(static_cast<uint64_t>(completed_mask | (token_bit - 1u)));
            const uint32_t next_pending_token_idx =
                (word_idx * CombineReduceState::kNumBitsPerWord + next_bit_idx) * kNumAIVs + token_idx % kNumAIVs;
            state.token_idx = next_pending_token_idx < num_tokens ? next_pending_token_idx : token_idx % kNumAIVs;
            continue;
        }

        bool all_routes_valid = (state.channel_idx == 0);
        if (state.channel_idx == 0) {
            uint64_t metadata = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++topk_slot_idx) {
                const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                if (topk_slot_idx == 0 || token_topk_idx % 2 == 0) {
                    metadata = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                }
                const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                if (dst_metadata == ~uint32_t{0}) {
                    all_routes_valid = false;
                } else if (!is_route_ready(dst_metadata)) {
                    state.token_idx = next_token_idx;
                    return false;
                }
            }
        }

        for (uint32_t channel_base = state.channel_idx; channel_base < kConfig.hidden; channel_base += num_chunk_channels) {
            const uint32_t num_channels = s4_min(kConfig.hidden - channel_base, num_chunk_channels);
            if constexpr (kHasRMSNorm) {
                wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, stage_idx);
            } else {
                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);
            }
            uint32_t num_inputs = 0;
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumCombineInputs; ++topk_slot_idx) {
                if (!all_routes_valid && topk_slot_idx < kConfig.num_topk &&
                    asc_load_dev(kWs.token_dst_metadata.get_ptr(buffer, token_idx * kConfig.num_topk + topk_slot_idx)) == ~uint32_t{0}) {
                    continue;
                }
                const auto src = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base;
                copy_gm_to_ub(
                    ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                    src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                ++num_inputs;
            }
            emit_chunk(stage_idx, token_idx, channel_base, num_inputs, num_channels);
            stage_idx = (stage_idx + 1) % kNumReduceStages;

            state.channel_idx = channel_base + num_channels;
            if (state.channel_idx == kConfig.hidden) {
                state.channel_idx = 0;
                state.token_idx = next_token_idx;
                state.reduced_token_mask[word_idx] |= token_bit;
                --state.num_remaining_tokens;
            }
            if (--num_steps == 0) {
                return state.num_remaining_tokens == 0;
            }
        }
    }
    return true;
}

template <typename epilogue_fn_t>
__aicore__ inline void combine_reduce_final(
    __gm__ uint8_t* buffer,
    __gm__ bfloat16_t* output,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t aiv_idx,
    CombineReduceState& reduce,
    __gm__ bfloat16_t* rms_weight,
    float rms_eps,
    const epilogue_fn_t& poll_epilogue) {
    constexpr auto& kConfig = kWs.config;
    if constexpr (!kLowLatency || kHasRMSNorm) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    }
    if constexpr (kHasRMSNorm) {
        notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
    }
    constexpr uint32_t kEnd = UBSizeBytes - ((kLowLatency && !kHasRMSNorm) ? kDataBlockBytes : 0u);
    constexpr auto ub_reduce_inputs = make_reduce_buffer<true>(0, kEnd);
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
    if constexpr (kHasRMSNorm) {
        constexpr uint32_t kWeightBytes = kConfig.hidden * sizeof(bfloat16_t);
        constexpr ub_ptr<bfloat16_t> ub_weight(1, kConfig.hidden, UBSizeBytes - 2 * kWeightBytes - sizeof(vector_float));
        copy_gm_to_ub(ub_weight, rms_weight, kWeightBytes);
        notify<PIPE_MTE2, PIPE_V>(kReduceFull);
        wait<PIPE_MTE2, PIPE_V>(kReduceFull);
    }
    constexpr uint32_t kPreloadStages =
        (!kLowLatency || kHasRMSNorm || kNumCombineInputs >= 32 || ub_reduce_inputs.shape_n < kConfig.hidden)
            ? 0u
            : final_reduce_stages();
    struct PreloadSlot {
        uint32_t tok = ~uint32_t{0}, valid = 0, pending = 0, meta[kConfig.num_topk]{};
    };
    PreloadSlot slots[kPreloadStages ? kPreloadStages : 1]{};
    wait_until([&]() __aicore__ {
        const uint32_t prev_rem = reduce.num_remaining_tokens;
        const bool reduce_done = advance_combine_reduce<true, kPreloadStages>(
            buffer, output, num_tokens, reduce, ub_reduce_inputs, rms_eps, rms_weight, ~0u, slots);
        if (poll_epilogue() && reduce_done) {
            return true;
        }
        if constexpr (kLowLatency) {
            if (reduce.num_remaining_tokens == prev_rem) {
                backoff();
            }
        }
        return false;
    }, [&]() __aicore__ {
        if (kHasSharedExperts && !reduce.shared_output_ready) {
            print_local_timeout(rank_idx);
            return;
        }
        const uint32_t peer_idx = reduce.blocking_rank_idx;
        print_peer_timeout(rank_idx, aiv_idx, peer_idx, asc_load_dev(kWs.combine_ready_prefix.get_ptr(buffer, peer_idx)), false);
    });

    for (uint32_t peer_idx = aiv_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAIVs) {
        const auto ready_prefix_ptr = kWs.combine_ready_prefix.get_ptr(buffer, peer_idx);
        wait_until([&]() __aicore__ {
            if (asc_load_dev(ready_prefix_ptr) == ~uint64_t{0}) {
                return true;
            }
            backoff();
            return false;
        }, [&]() __aicore__ {
            print_peer_timeout(rank_idx, aiv_idx, peer_idx, asc_load_dev(ready_prefix_ptr), true);
        });
    }
}

// ===========================================================================
// 8. AIC Bridge Functions (Called from TileLang `with T.Cube():`)
// ===========================================================================

struct AicState {
    LinearTaskState schedule{};
    ExpertCursor expert_cursors[2]{};
    uint32_t num_routed_m_blocks = 0;
    uint32_t metadata_ready = 0;
    uint32_t routed_l1b_initialized = 0;
};

__aicore__ inline void reset_cursor(ExpertCursor& c) {
    c.pool_block_end = 0;
    c.local_expert_idx = ~uint32_t{0};
    c.num_expert_tokens = 0;
    c.num_expert_m_blocks = 0;
}

__aicore__ inline void reset_reduce(CombineReduceState& r, uint32_t aiv_idx, uint32_t num_tokens) {
    r.token_idx = aiv_idx;
    r.channel_idx = 0;
    r.stage_idx = 0;
    r.num_remaining_tokens = num_tokens > aiv_idx ? cdiv(num_tokens - aiv_idx, kNumAIVs) : 0;
    r.shared_output_ready = 0;
    r.blocking_rank_idx = 0;
    for (uint32_t i = 0; i < kWs.config.num_ranks; ++i) {
        r.combine_ready_prefix[i] = 0;
    }
    constexpr uint32_t kMaskWords = cdiv(kWs.config.num_max_tokens_per_rank, kNumAIVs * CombineReduceState::kNumBitsPerWord);
    for (uint32_t i = 0; i < kMaskWords; ++i) {
        r.reduced_token_mask[i] = 0;
    }
}

__aicore__ inline void aic_init(int64_t* st_raw) {
    auto& st = *reinterpret_cast<AicState*>(st_raw);
    for (uint32_t i = 0; i < 4; ++i) {
        st.schedule.task_base[i] = 0;
    }
    reset_cursor(st.expert_cursors[0]);
    reset_cursor(st.expert_cursors[1]);
    st.num_routed_m_blocks = 0;
    st.metadata_ready = 0;
    st.routed_l1b_initialized = 0;
    asc_set_mmad_direction_n();
}

__aicore__ inline int32_t aic_next_task(
    __gm__ uint8_t* buffer, int64_t* st_raw, uint32_t num_tokens, uint32_t core_idx, int32_t* out_meta) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<AicState*>(st_raw);
    const auto routed_m_block_count_ptr = kWs.routed_m_block_count.get_ptr(buffer);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? cdiv(num_tokens, BLOCK_M) : 0;
    const uint32_t reuse_shared_weights = num_shared_m_blocks > 1 ? 1u : 0u;

    while (true) {
        BlockPhase block_phase;
        const uint32_t task_idx = take_linear_task(
            num_tokens, st.num_routed_m_blocks, st.schedule, core_idx, block_phase, st.metadata_ready != 0);
        if (block_phase == BlockPhase::kDone) {
            out_meta[15] = static_cast<int32_t>(st.num_routed_m_blocks);
            return 0;
        }
        if (block_phase == BlockPhase::kNone) {
            wait_intra<PIPE_S, 0>(kMetadataFull);
            st.num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & kCountValueMask;
            st.metadata_ready = 1;
            continue;
        }

        const bool is_shared = (block_phase == BlockPhase::kSharedLinear1 || block_phase == BlockPhase::kSharedLinear2);
        const bool is_linear1 = (block_phase == BlockPhase::kLinear1 || block_phase == BlockPhase::kSharedLinear1);
        const uint32_t intermediate_hidden = is_shared ? kConfig.shared_intermediate_hidden : kConfig.intermediate_hidden;
        const uint32_t num_linear1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : kConfig.hidden / BLOCK_N;
        const uint32_t num_k = is_linear1 ? kConfig.hidden : intermediate_hidden;
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? s4_min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M)
                                           : st.expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const bool sf_reuse = is_shared ? (reuse_shared_weights != 0)
                                        : (pool_block_idx + 1 < st.expert_cursors[layer_idx].pool_block_end);
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
        const uint32_t weight_block_idx = is_shared
            ? n_block_idx
            : st.expert_cursors[layer_idx].local_expert_idx * num_n_blocks + n_block_idx;
        const uint32_t input_block_idx = is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx);

        int32_t first_routed_handoff = 0;
        if (!is_shared && !st.routed_l1b_initialized) {
            first_routed_handoff = 1;
            st.routed_l1b_initialized = 1;
        }

        out_meta[0] = is_shared ? 1 : 0;
        out_meta[1] = is_linear1 ? 1 : 0;
        out_meta[2] = static_cast<int32_t>(valid_m);
        out_meta[3] = static_cast<int32_t>(aligned_valid_m);
        out_meta[4] = static_cast<int32_t>(num_k);
        out_meta[5] = static_cast<int32_t>(num_sf_pairs);
        out_meta[6] = static_cast<int32_t>(pool_block_idx);
        out_meta[7] = static_cast<int32_t>(n_block_idx);
        out_meta[8] = static_cast<int32_t>(weight_block_idx);
        out_meta[9] = sf_reuse ? 1 : 0;
        out_meta[10] = static_cast<int32_t>(input_block_idx);
        out_meta[11] = first_routed_handoff;
        out_meta[12] = static_cast<int32_t>(num_shared_m_blocks);
        out_meta[13] = static_cast<int32_t>(num_linear1_n_blocks);
        out_meta[14] = static_cast<int32_t>(reuse_shared_weights);
        out_meta[15] = static_cast<int32_t>(st.num_routed_m_blocks);
        return 1;
    }
}

__aicore__ inline void aic_copy_shared_b_stage(
    __cbuf__ fp8_e4_t* l1b_base,
    uint32_t s_l1,
    __gm__ const fp8_e4_t* sh_w,
    uint32_t weight_block_idx,
    uint32_t k_idx,
    uint32_t valid_k,
    uint32_t num_k,
    int32_t reuse_shared) {
    __cbuf__ fp8_e4_t* l1b = l1b_base + static_cast<uint64_t>(s_l1) * (BLOCK_N * BLOCK_K);
    const uint64_t weight_offset = static_cast<uint64_t>(weight_block_idx) * BLOCK_N * num_k;
    asc_set_gm2l1_loop_size(1, 1);
    asc_copy_gm2l1_align(
        reinterpret_cast<__cbuf__ uint8_t*>(l1b),
        const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(sh_w) + weight_offset + static_cast<uint64_t>(k_idx) * BLOCK_N),
        1,
        BLOCK_N * valid_k,
        0,
        0,
        false,
        reuse_shared ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP,
        BLOCK_N * BLOCK_K,
        BLOCK_N * BLOCK_K);
}

__aicore__ inline void aic_copy_sfb_stage(
    __cbuf__ uint16_t* l1_sfb_base,
    uint32_t s_sf,
    __gm__ const uint16_t* w_sf_base,
    uint32_t weight_block_idx,
    uint32_t sf_pair,
    uint32_t num_cp,
    uint32_t num_sf_pairs,
    int32_t sf_reuse) {
    __cbuf__ uint16_t* dst = l1_sfb_base + static_cast<uint64_t>(s_sf) * (BLOCK_N * 32);
    const uint64_t off = (static_cast<uint64_t>(weight_block_idx) * num_sf_pairs + sf_pair) * BLOCK_N;
    asc_set_gm2l1_nz_para(1, 1, 32, 0);
    asc_copy_gm2l1_nd2nz(
        dst,
        const_cast<__gm__ uint16_t*>(w_sf_base + off),
        BLOCK_N * sizeof(uint16_t),
        sf_reuse ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP,
        num_cp,
        BLOCK_N,
        0,
        false);
}

__aicore__ inline void aic_copy_a_stage(
    __cbuf__ fp8_e4_t* l1a_base,
    uint32_t s_l1,
    __gm__ const fp8_e4_t* src_base,
    uint32_t m_offset,
    uint32_t k_offset,
    uint32_t valid_m,
    uint32_t valid_k,
    uint32_t num_k) {
    __cbuf__ fp8_e4_t* l1a = l1a_base + static_cast<uint64_t>(s_l1) * (BLOCK_M * BLOCK_K);
    asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(BLOCK_M), 0);
    asc_copy_gm2l1_nd2nz(
        l1a,
        const_cast<__gm__ fp8_e4_t*>(src_base + static_cast<uint64_t>(m_offset) * num_k + k_offset),
        num_k,
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        valid_m,
        valid_k,
        0,
        false);
}

__aicore__ inline void aic_copy_sfa_row_stage(
    __cbuf__ uint16_t* l1_sfa_base,
    uint32_t s_sf,
    __gm__ const uint16_t* sf_base,
    uint32_t m_offset,
    uint32_t sf_pair,
    uint32_t valid_m,
    uint32_t num_cp,
    uint32_t num_sf_pairs) {
    __cbuf__ uint16_t* dst = l1_sfa_base + static_cast<uint64_t>(s_sf) * (BLOCK_M * 32);
    const uint64_t off = static_cast<uint64_t>(m_offset) * num_sf_pairs + sf_pair;
    asc_set_gm2l1_nz_para(1, 1, 32, 0);
    asc_copy_gm2l1_dn2nz(
        dst,
        const_cast<__gm__ uint16_t*>(sf_base + off),
        num_sf_pairs * sizeof(uint16_t),
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        num_cp,
        valid_m,
        0,
        false);
}

__aicore__ inline void aic_copy_sfa_col_stage(
    __cbuf__ uint16_t* l1_sfa_base,
    uint32_t s_sf,
    __gm__ const uint16_t* sf_base,
    uint32_t blk_idx,
    uint32_t sf_pair,
    uint32_t valid_m,
    uint32_t num_cp,
    uint32_t num_sf_pairs) {
    __cbuf__ uint16_t* dst = l1_sfa_base + static_cast<uint64_t>(s_sf) * (BLOCK_M * 32);
    const uint64_t off = (static_cast<uint64_t>(blk_idx) * num_sf_pairs + sf_pair) * BLOCK_M;
    asc_set_gm2l1_nz_para(1, 1, 32, 0);
    asc_copy_gm2l1_nd2nz(
        dst,
        const_cast<__gm__ uint16_t*>(sf_base + off),
        BLOCK_M * sizeof(uint16_t),
        asc_load_l2_cache_mode::NORMAL_LAST_VICTIM,
        num_cp,
        valid_m,
        0,
        false);
}

__aicore__ inline void aic_load_l0a_m128_stage(
    __ca__ fp8_e4_t* l0a_base,
    uint32_t s_l0a,
    __cbuf__ fp8_e4_t* l1a_base,
    uint32_t s_l1,
    __cbuf__ uint16_t* l1_sfa_base,
    uint32_t s_sf,
    uint32_t m_fracs,
    uint32_t sf_in,
    int32_t wait_sf,
    uint32_t ev_sf) {
    __ca__ fp8_e4_t* l0a = l0a_base + static_cast<uint64_t>(s_l0a) * 32768;
    __cbuf__ fp8_e4_t* l1a = l1a_base + static_cast<uint64_t>(s_l1) * (BLOCK_M * BLOCK_K);
    __cbuf__ uint16_t* l1_sfa = l1_sfa_base + static_cast<uint64_t>(s_sf) * (BLOCK_M * 32);
    asc_copy_l12l0a(l0a, l1a, 0, 0, m_fracs, 8, 16, m_fracs);
    if (wait_sf) {
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(ev_sf));
    }
    asc_copy_l12l0a_mx(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(l0a)) / 16,
        reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sfa),
        0,
        sf_in,
        m_fracs,
        4,
        32,
        4);
}

__aicore__ inline void aic_load_l0b_and_mad_m128_stage(
    __cc__ float* l0c,
    __ca__ fp8_e4_t* l0a_base,
    uint32_t s_l0a,
    __cb__ fp8_e4_t* l0b_base,
    uint32_t s_l0b,
    __cbuf__ fp8_e4_t* l1b_base,
    uint32_t s_l1,
    __cbuf__ uint16_t* l1_sfb_base,
    uint32_t s_sf,
    uint32_t n0,
    uint32_t sf_in,
    uint32_t am,
    uint32_t unit_flag,
    int32_t clear_accum) {
    __ca__ fp8_e4_t* l0a = l0a_base + static_cast<uint64_t>(s_l0a) * 32768;
    __cb__ fp8_e4_t* l0b = l0b_base + static_cast<uint64_t>(s_l0b) * 32768;
    __cbuf__ fp8_e4_t* l1b = l1b_base + static_cast<uint64_t>(s_l1) * (BLOCK_N * BLOCK_K);
    __cbuf__ uint16_t* l1_sfb = l1_sfb_base + static_cast<uint64_t>(s_sf) * (BLOCK_N * 32);
    asc_copy_l12l0b(l0b, l1b, n0 / 16, 0, 8, 8, 16, 8);
    asc_copy_l12l0b_mx(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(l0b)) / 16,
        reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sfb),
        n0 / 16,
        sf_in,
        8,
        4,
        32,
        4);
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_l0b));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_l0b));
    asc_mmad_mx(
        l0c,
        l0a,
        l0b,
        am,
        256,
        128,
        static_cast<asc_unit_flag_mode>(unit_flag),
        true,
        false,
        clear_accum != 0);
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_l0b));
}

__aicore__ inline void aic_mmad_m128_k256(
    __cc__ float* l0c,
    __ca__ fp8_e4_t* l0a,
    __cb__ fp8_e4_t* l0b,
    uint32_t m_elems,
    int32_t uf,
    int32_t clear_accum) {
    // asc_mmad_mx arg order: (l0c, l0a, l0b, M, K=256, N=128, unit_flag, ...)
    asc_mmad_mx(l0c, l0a, l0b, m_elems, 256, 128, static_cast<asc_unit_flag_mode>(uf), true, false, clear_accum != 0);
}

__aicore__ inline void aic_wait_input(
    __gm__ uint8_t* buffer,
    uint32_t rank_idx,
    int32_t is_shared,
    int32_t is_linear1,
    uint32_t num_shared_m_blocks,
    uint32_t pool_block_idx,
    uint32_t num_linear1_n_blocks) {
    wait_for_block(
        buffer,
        rank_idx,
        is_linear1 ? kDispatched : kLinear1Ready,
        (is_shared ? 0u : num_shared_m_blocks) + pool_block_idx,
        is_linear1 ? kNumAICores : num_linear1_n_blocks);
}

__aicore__ inline void aic_wait_ring_output(
    __gm__ uint8_t* buffer, uint32_t rank_idx, uint32_t num_shared_m_blocks, uint32_t pool_block_idx) {
    constexpr uint32_t kRing = kWs.config.get_num_ring_blocks();
    if (pool_block_idx >= kRing) {
        const uint32_t block_end = cdiv(pool_block_idx - kRing + 1, kNumCompletionMBlocks) * kNumCompletionMBlocks;
        wait_for_block(buffer, rank_idx, kCombineSent, num_shared_m_blocks + block_end - 1, kNumAICores);
    }
}

__aicore__ inline void aic_store_issued(__gm__ uint8_t* buffer, uint32_t core_idx, uint32_t num_issued) {
    asc_store_dev(kWs.progress.num_issued_gemms.get_ptr(buffer, core_idx), num_issued);
}

__aicore__ inline void aic_copy_l0c_to_ub_m128(
    __ubuf__ bfloat16_t* ub_dst,
    __cc__ float* l0c_base,
    uint32_t m_elems,
    uint32_t aligned_m) {
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub(
        ub_dst,
        l0c_base + STORE_BLOCK_M * FRAC_MN,
        128,
        m_elems,
        BLOCK_N,
        aligned_m,
        1,
        static_cast<asc_dual_dst_mode>(0),
        static_cast<asc_unit_flag_mode>(3),
        static_cast<asc_quant_mode>(16),
        static_cast<asc_relu_pre_mode>(0),
        0,
        1,
        0,
        0);
}

__aicore__ inline void aic_cleanup(
    __gm__ uint8_t* buffer, uint32_t core_idx, uint32_t num_tokens, uint32_t num_routed_m_blocks) {
    constexpr auto& kConfig = kWs.config;
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? cdiv(num_tokens, BLOCK_M) : 0;
    if constexpr (kHasSharedExperts) {
        asc_sync_data_barrier(DSB_DDR);
    }
    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    for (uint32_t stage_idx = 0; stage_idx < kNumProgressStages; ++stage_idx) {
        for (uint32_t counter_idx = core_idx;
             counter_idx < (num_shared_m_blocks + num_routed_m_blocks) * kNumProgressShards;
             counter_idx += kNumAICores) {
            asc_store_dev(
                kWs.progress.blocks.get_ptr(buffer, stage_idx * kWs.num_max_progress_blocks * kNumProgressShards + counter_idx),
                uint32_t{0});
        }
    }
    asc_store_dev(kWs.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
    asc_store_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{0});
    for (uint32_t peer_idx = core_idx; peer_idx < kConfig.num_ranks; peer_idx += kNumAICores) {
        asc_store_dev(kWs.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
    }
    if (core_idx == 0) {
        asc_store_dev(kWs.routed_m_block_count.get_ptr(buffer), uint32_t{0});
        const uint64_t epoch = asc_load_dev(kWs.dispatch_epoch.get_ptr(buffer));
        const auto retired = kWs.retired.get_ptr(buffer);
        asc_store_dev(&retired->num_experts, uint64_t{kConfig.num_experts});
        asc_store_dev(&retired->metadata_end, kWs.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t));
        asc_store_dev(&retired->epoch, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
}

// ===========================================================================
// 9. AIV0 Bridge Functions (Metadata + Weight Scheduler + Early/Final Reduce)
// ===========================================================================

struct Aiv0State {
    LinearTaskState schedule{{0, 0, ~0u, ~0u}};
    ExpertCursor expert_cursors[2]{};
    CombineReduceState reduce{};
};

__aicore__ inline int32_t aiv0_init_and_metadata(
    __gm__ uint8_t* buffer,
    __gm__ int64_t* offsets,
    __gm__ int32_t* cum_stats,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx) {
    constexpr auto& kConfig = kWs.config;
    // Exact 1:1 with mega_moe.hpp line 1250: compiler places ub_offsets in low UB safely below SIMT VF stack
    alignas(32) __ubuf__ int64_t ub_offsets[kConfig.num_ranks];
    copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets), reinterpret_cast<__gm__ uint8_t*>(offsets),
                  1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
    notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
    wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
    asc_vf_call<build_metadata_vf>(
        dim3(kNumDispatchThreads, 1, 1), buffer, num_tokens, rank_idx, core_idx, ub_offsets, cum_stats);

    auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
    st.schedule.task_base[0] = 0;
    st.schedule.task_base[1] = 0;
    st.schedule.task_base[2] = ~uint32_t{0};
    st.schedule.task_base[3] = ~uint32_t{0};
    reset_cursor(st.expert_cursors[0]);
    reset_cursor(st.expert_cursors[1]);
    reset_reduce(st.reduce, 2 * core_idx, num_tokens);

    if constexpr (kHasRMSNorm) {
        notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
    } else if constexpr (!kLowLatency) {
        notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
    }

    notify<PIPE_V, PIPE_S>(kMetadataDone);
    wait<PIPE_V, PIPE_S>(kMetadataDone);
    const uint32_t num_routed_m_blocks = asc_load_dev(kWs.routed_m_block_count.get_ptr(buffer)) & kCountValueMask;

    asc_store_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), kMetadataComplete);
    notify_intra<PIPE_S, 0>(kMetadataFull);
    return static_cast<int32_t>(num_routed_m_blocks);
}

__aicore__ inline int32_t aiv0_next_task(
    __gm__ uint8_t* buffer,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t num_routed_m_blocks,
    uint32_t core_idx,
    int32_t* out_meta) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
    BlockPhase block_phase;
    const uint32_t task_idx = take_linear_task<true>(num_tokens, num_routed_m_blocks, st.schedule, core_idx, block_phase, true);
    if (block_phase == BlockPhase::kDone) {
        return 0;
    }
    const bool is_linear1 = (block_phase == BlockPhase::kLinear1);
    const uint32_t num_n_blocks = is_linear1 ? kConfig.get_num_linear1_n_blocks() : kConfig.get_num_linear2_n_blocks();
    const uint32_t num_k = is_linear1 ? kConfig.hidden : kConfig.intermediate_hidden;
    const uint32_t pool_block_idx = task_idx / num_n_blocks;
    const uint32_t n_block_idx = task_idx % num_n_blocks;
    const uint32_t layer_idx = is_linear1 ? 0 : 1;
    st.expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
    const int32_t l2_hint =
        (pool_block_idx + 1 < st.expert_cursors[layer_idx].pool_block_end)
            ? static_cast<int32_t>(asc_load_l2_cache_mode::NORMAL_LAST_VICTIM)
            : (st.expert_cursors[layer_idx].num_expert_m_blocks > 1
                   ? static_cast<int32_t>(asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM)
                   : static_cast<int32_t>(asc_load_l2_cache_mode::NOTALLOC_KEEP));
    const uint32_t weight_block_idx = st.expert_cursors[layer_idx].local_expert_idx * num_n_blocks + n_block_idx;

    out_meta[0] = is_linear1 ? 1 : 0;
    out_meta[1] = static_cast<int32_t>(num_k);
    out_meta[2] = static_cast<int32_t>(weight_block_idx);
    out_meta[3] = l2_hint;
    return 1;
}

__aicore__ inline void aiv0_load_fp4(
    __ubuf__ uint8_t* ub_fp4_slot,
    __gm__ const int8_t* w_base,
    uint32_t weight_block_idx,
    uint32_t k_idx,
    uint32_t valid_k,
    uint32_t num_k,
    int32_t l2_hint) {
    const auto weight_data = reinterpret_cast<__gm__ const uint8_t*>(w_base) +
                             static_cast<uint64_t>(weight_block_idx) * BLOCK_N * (num_k / 2) +
                             static_cast<uint64_t>(k_idx) * BLOCK_N / 2;
    copy_gm_to_ub(
        ub_fp4_slot,
        const_cast<__gm__ uint8_t*>(weight_data),
        1,
        valid_k * BLOCK_N / 2,
        valid_k * BLOCK_N / 2,
        static_cast<asc_load_l2_cache_mode>(l2_hint));
}

__aicore__ inline void aiv0_load_fp4_stage(
    uint32_t fp4_stage_idx,
    __gm__ const int8_t* w_base,
    uint32_t weight_block_idx,
    uint32_t k_idx,
    uint32_t valid_k,
    uint32_t num_k,
    int32_t l2_hint) {
    auto* ub_fp4_slot = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(fp4_stage_idx) * 32768u);
    aiv0_load_fp4(ub_fp4_slot, w_base, weight_block_idx, k_idx, valid_k, num_k, l2_hint);
}

__simd_vf__ inline void vf_cast_fp4_to_fp8_scaled_64k(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t kNumPackedBytesPerVector = sizeof(vector_int8_t) / 2;  // 128 B
    constexpr uint32_t kNumVectors = 8;
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_int8_t shift_right, shift_left, fp8_mask;
    asc_duplicate_scalar(shift_right, static_cast<int8_t>(2));
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(shift_left), uint16_t{4});
    asc_duplicate_scalar(fp8_mask, static_cast<int8_t>(0x9c));

    auto src_ptr = reinterpret_cast<__ubuf__ int8_t*>(src);
    auto dst_ptr = dst;
    for (uint32_t packed_byte_idx = 0; packed_byte_idx < 32768; packed_byte_idx += kNumVectors * kNumPackedBytesPerVector) {
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            vector_int8_t value;
            asc_loadalign_upsample_postupdate(value, src_ptr, kNumPackedBytesPerVector);
            asc_shiftleft(value, value, shift_left, mask);
            asc_shiftright(value, value, shift_right, mask);
            asc_and(value, value, fp8_mask, mask);
            asc_storealign_postupdate(dst_ptr, reinterpret_cast<vector_uint8_t&>(value), sizeof(vector_uint8_t), mask);
        }
    }
}

__aicore__ inline void aiv0_dequant_fp4_to_nz(uint32_t fp4_stage_idx, uint32_t nz_stage_idx) {
    // Full 256 KiB UB map in Decode (1:1 AscendC): [0..128K) = 4x32K ub_fp4, [128K..256K) = 2x64K ub_nz
    auto* src = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(fp4_stage_idx) * 32768u);
    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072u) + static_cast<uintptr_t>(nz_stage_idx) * 65536u);
    vf_cast_fp4_to_fp8_scaled_64k(src, dst);
}

__aicore__ inline void aiv0_copy_nz_to_l1b_stage(__cbuf__ fp8_e4_t* l1b_base, uint32_t s_l1b, uint32_t nz_stage_idx) {
    __cbuf__ uint8_t* l1b = reinterpret_cast<__cbuf__ uint8_t*>(l1b_base) + static_cast<uint64_t>(s_l1b) * (BLOCK_N * BLOCK_K);
    auto* ub_nz = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(131072u) + static_cast<uintptr_t>(nz_stage_idx) * 65536u);
    asc_copy_ub2l1(l1b, ub_nz, BLOCK_K / 32, BLOCK_N, 0, 0);
}

__aicore__ inline void aiv0_copy_nz_to_l1b(__cbuf__ fp8_e4_t* l1b_slot, __ubuf__ uint8_t* ub_nz) {
    asc_copy_ub2l1(reinterpret_cast<__cbuf__ uint8_t*>(l1b_slot), ub_nz, BLOCK_K / 32, BLOCK_N, 0, 0);
}

__aicore__ inline void aiv0_early_reduce(
    __gm__ uint8_t* buffer,
    __gm__ bfloat16_t* output,
    __gm__ bfloat16_t* rms_weight,
    int64_t* st_raw,
    uint32_t num_tokens,
    float rms_eps) {
    if constexpr (!kLowLatency) {
        auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
        // UB [0..128K): ub_fp4 (4x32K), UB [128K..192K): ub_nz (64K), UB [192K..256K): early reduce
        constexpr auto ub_reduce_inputs = make_reduce_buffer<false>(192 * 1024, UBSizeBytes);
        advance_combine_reduce<false>(buffer, output, num_tokens, st.reduce, ub_reduce_inputs, rms_eps, rms_weight, 1);
    }
}

__aicore__ inline void aiv0_final_reduce(
    __gm__ uint8_t* buffer,
    __gm__ bfloat16_t* output,
    __gm__ bfloat16_t* rms_weight,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    float rms_eps) {
    auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
    if constexpr (kLowLatency) {
        if constexpr (!kHasRMSNorm) {
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages()>(kReduceEmpty);
        }
        asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
    }
    combine_reduce_final(buffer, output, num_tokens, rank_idx, 2 * core_idx, st.reduce, rms_weight, rms_eps,
                         []() __aicore__ { return true; });
    if constexpr (kLowLatency) {
        asc_sync_inter_wait(PIPE_V, kCombinePushRetiredID);
    }
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
}

// ===========================================================================
// 10. AIV1 Bridge Functions (Epilogue Comm Loop + Dispatch Pull + Combine Push + Early/Final Reduce)
// ===========================================================================

// AIV1 UB map (exact 1:1 with AscendC mega_moe.hpp lines 774-789):
//   [0 .. 131072):        ub_accum (2 x 128 x 256 BF16 = 128 KiB, allocated by TileLang)
//   [131072 .. 131584):   ub_route_weights (128 FP32 = 512 B, allocated by TileLang)
//   [131584 .. 132608):   ub_output_sf (2 x 2 x 128 int16 = 1024 B, allocated by TileLang)
//   [132608 ..):          ub_pull_token, ub_pull_sf, ub_offsets, ub_progress_delta, ub_push_token, ub_reduce_inputs
inline constexpr uint32_t kAiv1NumOutputSFPairs = 2;
inline constexpr uint32_t kAiv1UBAlign = 32;
inline constexpr ub_ptr<bfloat16_t> kUbAccum(STORE_BLOCK_M, BLOCK_N, 0);
inline constexpr ub_ptr<float> kUbRouteWeights(1, STORE_BLOCK_M, kUbAccum.offset(kNumEpilogueStages));
inline constexpr ub_ptr<int16_t> kUbOutputSF(kAiv1NumOutputSFPairs, STORE_BLOCK_M, kUbRouteWeights.offset(1));
inline constexpr ub_ptr<uint8_t> kUbPullToken(1, kWs.config.hidden, kUbOutputSF.offset(kNumEpilogueStages));
inline constexpr ub_ptr<int16_t> kUbPullSF(
    1, aligned(kWs.config.num_input_sf_pairs * sizeof(int16_t), kAiv1UBAlign) / sizeof(int16_t),
    kUbPullToken.offset(kNumPullStages));
inline constexpr ub_ptr<int64_t> kUbOffsets(1, kWs.config.num_ranks, aligned(kUbPullSF.offset(kNumPullStages), kAiv1UBAlign));
inline constexpr ub_ptr<uint32_t> kUbProgressDelta(
    1, kAiv1UBAlign / sizeof(uint32_t), aligned(kUbOffsets.offset(1), kAiv1UBAlign));
inline constexpr ub_ptr<bfloat16_t> kUbPushToken(1, kWs.config.hidden, kUbProgressDelta.offset(1));
inline constexpr ub_ptr<uint64_t> kUbReadySentinel(
    1, kDataBlockBytes / sizeof(uint64_t), UBSizeBytes - (kLowLatency ? kDataBlockBytes : 0u));
static_assert(kUbPushToken.offset(kNumPushStagesWithEarlyReduce) <= kUbReadySentinel.addr,
              "AIV1 push UB overflow in Stage 4");
inline constexpr auto kAiv1UbReduceInputs =
    make_reduce_buffer<false>(kUbPushToken.offset(kNumPushStagesWithEarlyReduce), UBSizeBytes);
inline constexpr uint32_t kAiv1NumPushStagesInUB =
    (kUbReadySentinel.addr - kUbPushToken.addr) / kUbPushToken.size_per_stage();
inline constexpr uint32_t kAiv1NumPushStages =
    kLowLatency ? (kAiv1NumPushStagesInUB < kNumPushStagesMax ? kAiv1NumPushStagesInUB : kNumPushStagesMax)
                : kNumPushStagesWithEarlyReduce;

static_assert(kLowLatency || (kAiv1UbReduceInputs.offset(kNumReduceStages) <= UBSizeBytes && kAiv1UbReduceInputs.shape_n > 0),
              "AIV1 UB overflow in Stage 4");

struct DispatchPullState {
    __gm__ uint32_t* src_m_end = nullptr;
    uint32_t pool_block_idx = 0;
    uint32_t stage_idx = 0;
    uint32_t m_idx_in_block = 0;
    uint32_t valid_m = 0;
    ExpertCursor expert{};
    uint32_t src_m_stride = 1;
    uint32_t src_m_step = 0;
    uint32_t src_m_idx = 0;
    uint32_t src_rank_idx = 0;
};

struct EpilogueState {
    LinearTaskState schedule{};
    ExpertCursor expert{};
    uint32_t task_idx = 0;
    uint32_t valid_m = 0;
    BlockPhase phase = BlockPhase::kNone;
    uint32_t m_idx_in_block = 0;
    uint32_t num_completed_gemms = 0;
};

struct CombinePushState {
    ExpertCursor expert{};
    uint32_t stage_idx = 0;
    uint32_t pool_block_idx = 0;
    uint32_t m_idx_in_block = 0;
    uint32_t valid_m = 0;
};

struct Aiv1State {
    uint32_t num_routed_m_blocks = 0;
    uint32_t metadata_ready = 0;
    uint32_t num_shared_m_blocks = 0;
    uint32_t _pad = 0;
    uint64_t published_prefix = 0;
    uint32_t prev_prog[6]{0, 0, 0, 0, 0, 0};
    DispatchPullState pull{};
    EpilogueState epi{};
    CombinePushState push{};
    CombineReduceState reduce{};
};

static_assert(sizeof(AicState) <= 16 * sizeof(int64_t), "AicState overflow");
static_assert(sizeof(Aiv0State) <= 64 * sizeof(int64_t), "Aiv0State overflow");
static_assert(sizeof(Aiv1State) <= 64 * sizeof(int64_t), "Aiv1State overflow");

__aicore__ inline void aiv1_publish_block_progress(
    __gm__ uint8_t* buffer, uint32_t core_idx, ProgressStage stage, uint32_t slot_idx) {
    const auto progress = kWs.progress.blocks.get_ptr(
        buffer, kWs.config.get_progress_idx(stage, slot_idx, core_idx % kNumProgressShards, kWs.num_max_progress_blocks));
    if (stage == kLinear2Ready) {
        asc_atomic_add(progress, uint32_t{1});
        return;
    }
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_pipe(PIPE_MTE3);
    asc_set_atomic_add_int32();
    copy_ub_to_gm(progress, kUbProgressDelta.ptr(), 1, kUbProgressDelta.shape_n, kAiv1UBAlign,
                  asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
    asc_set_atomic_none();
}

__aicore__ inline void aiv1_init(
    __gm__ uint8_t* buffer, __gm__ int64_t* offsets, int64_t* st_raw, uint32_t num_tokens, uint32_t core_idx) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    st.num_routed_m_blocks = 0;
    st.metadata_ready = 0;
    st.num_shared_m_blocks = kHasSharedExperts ? cdiv(num_tokens, BLOCK_M) : 0;
    st._pad = 0;
    st.published_prefix = core_idx >= kConfig.num_ranks ? ~uint64_t{0} : 0;
    st.pull.src_m_end = nullptr;
    st.pull.pool_block_idx = 0;
    st.pull.stage_idx = 0;
    st.pull.m_idx_in_block = core_idx;
    st.pull.valid_m = 0;
    reset_cursor(st.pull.expert);
    st.pull.src_m_stride = 1;
    st.pull.src_m_step = 0;
    st.pull.src_m_idx = 0;
    st.pull.src_rank_idx = 0;
    for (uint32_t i = 0; i < 4; ++i) {
        st.epi.schedule.task_base[i] = 0;
    }
    reset_cursor(st.epi.expert);
    st.epi.task_idx = 0;
    st.epi.valid_m = 0;
    st.epi.phase = BlockPhase::kNone;
    st.epi.m_idx_in_block = 0;
    st.epi.num_completed_gemms = 0;
    reset_cursor(st.push.expert);
    st.push.stage_idx = 0;
    st.push.pool_block_idx = 0;
    st.push.m_idx_in_block = core_idx;
    st.push.valid_m = 0;
    reset_reduce(st.reduce, 2 * core_idx + 1, num_tokens);

    if constexpr (kHasRMSNorm) {
        notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
    } else if constexpr (!kLowLatency) {
        notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
    }
    notify_intra<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
    notify_intra<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    for (uint32_t i = 0; i < kUbProgressDelta.shape_n; ++i) {
        kUbProgressDelta.ptr()[i] = (i == 0) ? 1u : 0u;
    }
    if constexpr (kLowLatency) {
        kUbReadySentinel.ptr()[0] = ~uint64_t{0};
        for (uint32_t i = 1; i < kUbReadySentinel.shape_n; ++i) {
            kUbReadySentinel.ptr()[i] = 0;
        }
    }
    asc_sync_data_barrier(DSB_UB);
    copy_gm_to_ub(kUbOffsets.ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(offsets),
                  1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
    notify<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
    wait<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
}

__aicore__ inline void aiv1_advance_combine_completion(
    __gm__ uint8_t* buffer, Aiv1State& st, uint32_t rank_idx, uint32_t core_idx) {
    constexpr auto& kConfig = kWs.config;
    if (st.published_prefix == ~uint64_t{0}) {
        return;
    }
    const uint32_t pool_block_end =
        s4_min(static_cast<uint32_t>(st.published_prefix) + kNumCompletionMBlocks, st.num_routed_m_blocks);
    if (st.push.pool_block_idx < pool_block_end) {
        return;
    }
    if (pool_block_end != 0 &&
        !is_block_ready(buffer, kCombineSent, st.num_shared_m_blocks + pool_block_end - 1, kNumAICores)) {
        return;
    }
    st.published_prefix = (pool_block_end == st.num_routed_m_blocks) ? ~uint64_t{0} : pool_block_end;
    asc_sync_data_barrier(DSB_DDR);
    for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores) {
        asc_store_dev(
            sym_map(kWs.combine_ready_prefix.get_ptr(buffer, rank_idx),
                    (rank_idx + step_idx) % kConfig.num_ranks, kUbOffsets.ptr()),
            st.published_prefix);
    }
}

__aicore__ inline int32_t aiv1_poll_epilogue_impl(
    __gm__ uint8_t* buffer,
    Aiv1State& st,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    int32_t* epi_meta,
    bool routed_push_submitted) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kNumFirstWaveBlocks = cdiv(kNumAICores, kConfig.get_num_linear1_n_blocks());
    auto& epi = st.epi;

    if constexpr (kLowLatency) {
        if (!routed_push_submitted) {
            st.prev_prog[0] = st.pull.pool_block_idx;
            st.prev_prog[1] = st.pull.m_idx_in_block;
            st.prev_prog[2] = st.epi.num_completed_gemms;
            st.prev_prog[3] = st.epi.m_idx_in_block;
            st.prev_prog[4] = st.push.pool_block_idx;
            st.prev_prog[5] = st.push.m_idx_in_block;
        }
    }
    if (!kLowLatency && st.metadata_ready) {
        aiv1_advance_combine_completion(buffer, st, rank_idx, core_idx);
    }

    if (epi.phase == BlockPhase::kNone) {
        epi.task_idx = take_linear_task(num_tokens, st.num_routed_m_blocks, epi.schedule, core_idx, epi.phase, st.metadata_ready != 0);
    }
    if (!st.metadata_ready && (kLowLatency || epi.phase != BlockPhase::kSharedLinear1) &&
        asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx)) == kMetadataComplete) {
        asc_sync_data_barrier(DSB_DDR);
        st.num_routed_m_blocks = asc_load_dev(kWs.routed_m_block_count.get_ptr(buffer)) & kCountValueMask;
        st.metadata_ready = 1;
    }
    if (epi.phase == BlockPhase::kNone || epi.phase == BlockPhase::kDone) {
        return 0;
    }
    if constexpr (kLowLatency) {
        const uint32_t first_wave_target =
            st.metadata_ready ? s4_min(kNumFirstWaveBlocks, st.num_routed_m_blocks) : kNumFirstWaveBlocks;
        if ((epi.phase == BlockPhase::kSharedLinear1 && st.pull.pool_block_idx < first_wave_target) ||
            (epi.phase == BlockPhase::kSharedLinear2 && !routed_push_submitted)) {
            return 0;
        }
    }
    const auto num_issued_gemms_ptr = kWs.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    if (epi.m_idx_in_block == 0 && asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms) {
        return 0;
    }

    const bool is_shared = (epi.phase == BlockPhase::kSharedLinear1 || epi.phase == BlockPhase::kSharedLinear2);
    const bool is_linear1 = (epi.phase == BlockPhase::kLinear1 || epi.phase == BlockPhase::kSharedLinear1);
    const uint32_t num_n_blocks = is_linear1
        ? (is_shared ? kConfig.get_num_shared_linear1_n_blocks() : kConfig.get_num_linear1_n_blocks())
        : kConfig.get_num_linear2_n_blocks();
    const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;

    if (!is_linear1) {
        wait_intra<PIPE_S, 1>(kLinear2Full, epi.num_completed_gemms % kNumEpilogueStages);
        notify_intra<PIPE_S, 1>(kLinear2Empty, epi.num_completed_gemms % kNumEpilogueStages);
        ++epi.num_completed_gemms;
        if (!is_shared) {
            aiv1_publish_block_progress(buffer, core_idx, kLinear2Ready, st.num_shared_m_blocks + pool_block_idx);
        } else {
            const uint32_t local_n = num_n_blocks / kNumLocalityDomains;
            const uint32_t local_task_idx = pool_block_idx * local_n + (epi.task_idx % num_n_blocks) % local_n;
            if (local_task_idx + kNumAICoresPerDomain >= st.num_shared_m_blocks * local_n) {
                aiv1_publish_block_progress(buffer, core_idx, kLinear2Ready, 0);
            }
        }
        epi.phase = BlockPhase::kNone;
        return 0;
    }

    if (!is_shared && epi.m_idx_in_block == 0 && pool_block_idx >= kConfig.get_num_ring_blocks() &&
        !is_block_ready(buffer, kLinear2Ready, st.num_shared_m_blocks + pool_block_idx - kConfig.get_num_ring_blocks(),
                        kConfig.get_num_linear2_n_blocks())) {
        return 0;
    }

    if (epi.m_idx_in_block == 0) {
        epi.valid_m = is_shared ? s4_min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M)
                                : epi.expert.advance_to(buffer, pool_block_idx);
    }
    const uint32_t stage_idx = epi.m_idx_in_block / STORE_BLOCK_M;
    const uint32_t stage_m_begin = stage_idx * STORE_BLOCK_M;
    const uint32_t stage_valid_m = s4_min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);

    if (!is_shared) {
        const auto route_weights =
            kWs.routed.topk_weights.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + stage_m_begin);
        wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
        copy_gm_to_ub(kUbRouteWeights.ptr(), route_weights, 1, stage_valid_m,
                      stage_valid_m * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_V>(kTopkFull);
    }
    wait_intra<PIPE_V, 1>(kLinear1Full, stage_idx);
    if (!is_shared) {
        wait<PIPE_MTE2, PIPE_V>(kTopkFull);
    }

    epi_meta[0] = is_shared ? 1 : 0;
    epi_meta[1] = static_cast<int32_t>(stage_idx);
    epi_meta[2] = static_cast<int32_t>(stage_valid_m);
    epi_meta[3] = static_cast<int32_t>(pool_block_idx);
    epi_meta[4] = static_cast<int32_t>(epi.task_idx % num_n_blocks);
    epi_meta[5] = static_cast<int32_t>(num_n_blocks);
    return 1;
}

__aicore__ inline int32_t aiv1_poll_epilogue(
    __gm__ uint8_t* buffer,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    int32_t* epi_meta) {
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    return aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, epi_meta, !kLowLatency);
}

__aicore__ inline void aiv1_finish_epilogue_stage(
    __gm__ uint8_t* buffer,
    int64_t* st_raw,
    uint32_t core_idx,
    int32_t is_shared,
    int32_t stage_idx,
    int32_t stage_valid_m,
    int32_t pool_block_idx,
    int32_t n_block_idx,
    int32_t num_n_blocks) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    auto& epi = st.epi;

    epi.m_idx_in_block += static_cast<uint32_t>(stage_valid_m);
    if (!is_shared) {
        notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    }
    notify<PIPE_V, PIPE_MTE3>(kQuantFull);
    wait<PIPE_V, PIPE_MTE3>(kQuantFull);

    const uint32_t stage_m_begin = static_cast<uint32_t>(stage_idx) * STORE_BLOCK_M;
    const uint64_t output_m_idx =
        static_cast<uint64_t>(is_shared ? static_cast<uint32_t>(pool_block_idx)
                                        : kConfig.get_ring_block_idx(static_cast<uint32_t>(pool_block_idx))) *
        BLOCK_M;
    const auto dst_layout = is_shared ? kWs.shared_l2_acts : kWs.routed.l2_acts;
    const uint32_t num_cols = static_cast<uint32_t>(num_n_blocks) * (BLOCK_N / 2);
    const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;
    const auto dst = dst_layout.data.get_ptr(
        buffer, (output_m_idx + stage_m_begin) * num_cols + static_cast<uint32_t>(n_block_idx) * (BLOCK_N / 2));
    const auto dst_sf = dst_layout.sf.get_ptr(
        buffer, output_m_idx * num_sf_pairs + static_cast<uint32_t>(n_block_idx) * kAiv1NumOutputSFPairs * BLOCK_M + stage_m_begin);

    copy_ub_to_gm(
        dst,
        ub_ptr<uint8_t>(STORE_BLOCK_M, BLOCK_N / 2, kUbAccum[stage_idx].addr).ptr(),
        static_cast<uint32_t>(stage_valid_m),
        BLOCK_N / 2,
        num_cols,
        kWriteThroughShare);
    copy_ub_to_gm(
        dst_sf,
        kUbOutputSF[stage_idx].ptr(),
        kAiv1NumOutputSFPairs,
        static_cast<uint32_t>(stage_valid_m),
        BLOCK_M * sizeof(int16_t),
        kWriteThroughShare,
        STORE_BLOCK_M * sizeof(int16_t));
    notify_intra<PIPE_MTE3, 1>(kLinear1Empty, static_cast<uint32_t>(stage_idx));

    if (epi.m_idx_in_block != epi.valid_m) {
        return;
    }
    epi.m_idx_in_block = 0;
    ++epi.num_completed_gemms;
    aiv1_publish_block_progress(
        buffer, core_idx, kLinear1Ready,
        (is_shared ? 0u : st.num_shared_m_blocks) + static_cast<uint32_t>(pool_block_idx));
    epi.phase = BlockPhase::kNone;
}

__aicore__ inline void aiv1_advance_dispatch_pull(
    __gm__ uint8_t* buffer, Aiv1State& st, uint32_t rank_idx, uint32_t core_idx) {
    constexpr auto& kConfig = kWs.config;
    auto& pull = st.pull;
    if (pull.m_idx_in_block == core_idx) {
        if (pull.pool_block_idx >= kConfig.get_num_ring_blocks() &&
            !is_block_ready(buffer, kLinear1Ready,
                            st.num_shared_m_blocks + pull.pool_block_idx - kConfig.get_num_ring_blocks(),
                            kConfig.get_num_linear1_n_blocks())) {
            return;
        }
        uint32_t expert_m_begin = 0;
        pull.valid_m = pull.expert.advance_to(buffer, pull.pool_block_idx, &expert_m_begin, st.metadata_ready == 0);
        if (pull.valid_m == 0) {
            return;
        }
        if (expert_m_begin == 0) {
            pull.src_m_end = kWs.expert_src_m_end.get_ptr(buffer, pull.expert.local_expert_idx * kConfig.src_m_end_gm_stride);
            for (uint32_t src_rank_idx = 0; src_rank_idx < kConfig.num_ranks; src_rank_idx += kDCacheLineBytes / sizeof(uint32_t)) {
                __asc_aicore::asc_dcci_single(pull.src_m_end + src_rank_idx);
            }
            pull.src_m_stride = asc_load_dev(kWs.expert_src_m_stride.get_ptr(buffer, pull.expert.local_expert_idx));
            pull.src_m_step = kNumAICores * pull.src_m_stride % pull.expert.num_expert_tokens;
        }
        pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + core_idx) * pull.src_m_stride % pull.expert.num_expert_tokens;
        if (pull.src_rank_idx != 0 && pull.src_m_idx < pull.src_m_end[pull.src_rank_idx - 1]) {
            pull.src_rank_idx = 0;
        }
    }

    constexpr uint32_t kPullRowsPerCall = kLowLatency ? cdiv(BLOCK_M, kNumAICores) : kNumCommRowsPerStep;
    for (uint32_t step_idx = 0; step_idx < kPullRowsPerCall && pull.m_idx_in_block < pull.valid_m; ++step_idx) {
        const uint32_t m_idx_in_block = pull.m_idx_in_block;
        pull.m_idx_in_block += kNumAICores;
        const uint32_t stage_idx = pull.stage_idx;
        pull.stage_idx = (pull.stage_idx + 1) % kNumPullStages;
        const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
        const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
        while (pull.src_m_idx >= pull.src_m_end[pull.src_rank_idx]) {
            ++pull.src_rank_idx;
        }
        const uint32_t src_rank_idx = pull.src_rank_idx;
        const uint32_t src_slot_idx = pull.src_m_idx - (src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1]);

        pull.src_m_idx += pull.src_m_step;
        if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
            pull.src_m_idx -= pull.expert.num_expert_tokens;
            pull.src_rank_idx = 0;
        }
        const auto remote_base = sym_map(buffer, src_rank_idx, kUbOffsets.ptr());

        wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
        uint64_t token_metadata = 0;
        if constexpr (kLowLatency) {
            const auto metadata_ptr = kWs.fast_src_metadata.get_ptr(
                buffer, kConfig.get_src_metadata_idx(
                            pull.expert.local_expert_idx, src_rank_idx, src_slot_idx, kNumFastSrcSlotsPerExpert));
            wait_until([&]() __aicore__ {
                if (((token_metadata = asc_load_dev(metadata_ptr)) & kRecordArrivalBit) != 0) {
                    return true;
                }
                backoff();
                return false;
            }, [&]() __aicore__ { print_local_timeout(rank_idx); });
            asc_store_dev(metadata_ptr, uint64_t{0});
            token_metadata &= ~uint64_t{kRecordArrivalBit};
        } else {
            token_metadata = asc_load_dev(kWs.src_token_metadata.get_ptr(
                buffer, kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx)));
        }
        const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
        const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;

        copy_gm_to_ub(
            kUbPullToken[stage_idx],
            kWs.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden),
            kConfig.hidden,
            kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        copy_gm_to_ub(
            kUbPullSF[stage_idx].ptr(),
            kWs.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
            1, kConfig.num_input_sf_pairs, kConfig.num_input_sf_pairs * sizeof(int16_t),
            kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

        wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
        copy_ub_to_gm(
            kWs.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden),
            kUbPullToken[stage_idx].ptr(), 1, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
        copy_ub_to_gm(
            kWs.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
            kUbPullSF[stage_idx].ptr(), 1, kConfig.num_input_sf_pairs,
            kConfig.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);

        const uint64_t combine_m_idx = kConfig.get_combine_m_idx(token_topk_idx % kConfig.num_topk, src_token_idx);
        asc_store_dev(kWs.routed.topk_weights.get_ptr<uint32_t>(buffer, pool_m_idx),
                      static_cast<uint32_t>(token_metadata >> 32));
        asc_store_dev(kWs.routed.src_metadata.get_ptr(buffer, pool_m_idx),
                      static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
    }

    if (pull.m_idx_in_block >= pull.valid_m) {
        aiv1_publish_block_progress(buffer, core_idx, kDispatched, st.num_shared_m_blocks + pull.pool_block_idx);
        ++pull.pool_block_idx;
        pull.m_idx_in_block = core_idx;
    }
}

__aicore__ inline void aiv1_advance_combine_push(__gm__ uint8_t* buffer, Aiv1State& st, uint32_t core_idx) {
    constexpr auto& kConfig = kWs.config;
    auto& push = st.push;
    if (push.pool_block_idx == st.num_routed_m_blocks ||
        (push.m_idx_in_block == core_idx &&
         !is_block_ready(buffer, kLinear2Ready, st.num_shared_m_blocks + push.pool_block_idx,
                         kConfig.get_num_linear2_n_blocks()))) {
        return;
    }
    const uint32_t pool_block_idx = push.pool_block_idx;
    if (push.m_idx_in_block == core_idx) {
        push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
    }
    const auto src_metadata_base = kWs.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
    const auto src_block = kWs.routed.output.get_ptr(buffer, kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden);

    constexpr uint32_t kPushRowsPerCall = kLowLatency ? 1u : kNumCommRowsPerStep;
    for (uint32_t step_idx = 0; step_idx < kPushRowsPerCall && push.m_idx_in_block < push.valid_m; ++step_idx) {
        const uint32_t m_idx_in_block = push.m_idx_in_block;
        push.m_idx_in_block += kNumAICores;
        const uint32_t stage_idx = push.stage_idx;
        if (++push.stage_idx == kAiv1NumPushStages) {
            push.stage_idx = 0;
        }
        const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
        const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
        const auto src = src_block + m_idx_in_block * kConfig.hidden;

        asc_lock(PIPE_MTE2, stage_idx);
        copy_gm_to_ub(kUbPushToken[stage_idx], src, kConfig.hidden * sizeof(bfloat16_t),
                      asc_load_l2_cache_mode::NOTALLOC_DROP);
        asc_unlock(PIPE_MTE2, stage_idx);

        const uint32_t dst_rank_idx = combine_metadata >> 24;
        const auto dst = sym_map(
            kWs.combine_input.get_ptr(buffer, static_cast<uint64_t>(combine_m_idx) * kConfig.hidden),
            dst_rank_idx, kUbOffsets.ptr());

        asc_lock(PIPE_MTE3, stage_idx);
        copy_ub_to_gm(dst, kUbPushToken[stage_idx].ptr(), 1, kConfig.hidden,
                      kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        asc_unlock(PIPE_MTE3, stage_idx);
    }

    if (push.m_idx_in_block >= push.valid_m) {
        push.m_idx_in_block = core_idx;
        ++push.pool_block_idx;
        if ((!kLowLatency || st.num_routed_m_blocks > kConfig.get_num_ring_blocks()) &&
            (push.pool_block_idx % kNumCompletionMBlocks == 0 ||
             (!kLowLatency && push.pool_block_idx == st.num_routed_m_blocks))) {
            aiv1_publish_block_progress(buffer, core_idx, kCombineSent, st.num_shared_m_blocks + push.pool_block_idx - 1);
        }
    }
}

__aicore__ inline int32_t aiv1_tick_comm(
    __gm__ uint8_t* buffer,
    __gm__ bfloat16_t* output,
    __gm__ bfloat16_t* rms_weight,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    float rms_eps) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kNumFirstWaveBlocks = cdiv(kNumAICores, kConfig.get_num_linear1_n_blocks());
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    const bool pull_finished = (st.metadata_ready != 0) && (st.pull.pool_block_idx == st.num_routed_m_blocks);
    if (pull_finished &&
        (st.epi.phase == BlockPhase::kDone || (kLowLatency && st.epi.phase == BlockPhase::kSharedLinear2)) &&
        (kLowLatency || st.published_prefix == ~uint64_t{0}) && st.push.pool_block_idx == st.num_routed_m_blocks) {
        return 1;
    }
    if (!pull_finished && (st.metadata_ready != 0 || (kLowLatency && st.pull.pool_block_idx < kNumFirstWaveBlocks))) {
        aiv1_advance_dispatch_pull(buffer, st, rank_idx, core_idx);
    }
    if (st.metadata_ready != 0) {
        aiv1_advance_combine_push(buffer, st, core_idx);
    }
    if constexpr (!kLowLatency) {
        if (pull_finished && st.epi.m_idx_in_block == 0) {
            advance_combine_reduce<false>(buffer, output, num_tokens, st.reduce, kAiv1UbReduceInputs, rms_eps, rms_weight, 2);
        }
    } else {
        const bool progressed =
            (st.pull.pool_block_idx != st.prev_prog[0]) || (st.pull.m_idx_in_block != st.prev_prog[1]) ||
            (st.epi.num_completed_gemms != st.prev_prog[2]) || (st.epi.m_idx_in_block != st.prev_prog[3]) ||
            (st.push.pool_block_idx != st.prev_prog[4]) || (st.push.m_idx_in_block != st.prev_prog[5]);
        if (!progressed) {
            backoff();
        }
    }
    return 0;
}

__aicore__ inline void aiv1_final_reduce(
    __gm__ uint8_t* buffer,
    __gm__ bfloat16_t* output,
    __gm__ bfloat16_t* rms_weight,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    float rms_eps) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    if constexpr (kLowLatency) {
        if constexpr (!kHasRMSNorm) {
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages()>(kReduceEmpty);
        }
        asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        asc_sync_inter_wait(PIPE_MTE3, kCombinePushRetiredID);
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores) {
            copy_ub_to_gm(
                sym_map(kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, rank_idx),
                        (rank_idx + step_idx) % kConfig.num_ranks, kUbOffsets.ptr()),
                kUbReadySentinel.ptr<uint32_t>(), 1, 8, kDataBlockBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        }
    }
    combine_reduce_final(buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, st.reduce, rms_weight, rms_eps,
                         [&]() __aicore__ {
                             if (st.epi.phase != BlockPhase::kDone) {
                                 int32_t dummy_meta[8];
                                 aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true);
                             }
                             return st.epi.phase == BlockPhase::kDone;
                         });
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
}

}  // namespace tl_mega_s4
