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
#ifndef TL_S4_SGLANG_SHARED
#define TL_S4_SGLANG_SHARED 0
#endif
#ifndef TL_S4_SGLANG_ROUTED_SCALE_BITS
#define TL_S4_SGLANG_ROUTED_SCALE_BITS 0x3f800000u
#endif
#ifndef TL_S4_USE_SENTINEL
#define TL_S4_USE_SENTINEL 0
#endif
#ifndef TL_S4_COMBINE_URMA
#define TL_S4_COMBINE_URMA 0
#endif
#ifndef TL_S4_DISPATCH_URMA
#define TL_S4_DISPATCH_URMA 0
#endif
#ifndef TL_S4_DISPATCH_URMA_EXPERTS
#define TL_S4_DISPATCH_URMA_EXPERTS 0
#endif
#ifndef TL_S4_PROF_ENABLE
#define TL_S4_PROF_ENABLE 0
#endif
#ifndef TL_S4_PROF_EV
#define TL_S4_PROF_EV(ws, pr, tag, a0, a1, a2) do {} while (false)
#define TL_S4_PROF_WAIT_SET(ws, pr, btag, reason, a1, a2) do {} while (false)
#define TL_S4_PROF_WAIT_CLR(ws, pr) do {} while (false)
#define TL_S4_PROF_SYNC_MTE2(pr) do {} while (false)
#define TL_S4_PROF_SYNC_V(pr) do {} while (false)
#define TL_S4_PROF_SYNC_MTE3(pr) do {} while (false)
#endif
#ifndef TL_S4_SOFT_CLAMP
#define TL_S4_SOFT_CLAMP 0
#endif
#ifndef TL_S4_OPT_META
#define TL_S4_OPT_META 0
#endif
#ifndef TL_S4_OPT_DISP
#define TL_S4_OPT_DISP 0
#endif
#ifndef TL_S4_OPT_AIV0_PREREDUCE
#define TL_S4_OPT_AIV0_PREREDUCE 0
#endif
#ifndef TL_S4_OPT_TAIL_COMB
#define TL_S4_OPT_TAIL_COMB 0
#endif
#ifndef TL_S4_OPT_REDUCE_STEAL
#define TL_S4_OPT_REDUCE_STEAL 0
#endif
#ifndef TL_S4_OPT_HYBRID_SHARDED_REDUCE
#define TL_S4_OPT_HYBRID_SHARDED_REDUCE 0
#endif
#ifndef TL_S4_OPT_SCALAR_DISP_PUB
#define TL_S4_OPT_SCALAR_DISP_PUB 0
#endif
#ifndef TL_S4_OPT_COOP_DISP_AIV0
#define TL_S4_OPT_COOP_DISP_AIV0 0
#endif
#ifndef TL_S4_OPT_COOP_DISP_BLKS
#define TL_S4_OPT_COOP_DISP_BLKS 0
#endif
#ifndef TL_S4_OPT_COOP_W1_PRELOAD
#define TL_S4_OPT_COOP_W1_PRELOAD 0
#endif
#ifndef TL_S4_OPT_STREAM_E0
#define TL_S4_OPT_STREAM_E0 0
#endif
#ifndef TL_S4_OPT_EARLY_E0
#define TL_S4_OPT_EARLY_E0 0
#endif
#ifndef TL_S4_OPT_DISP_PRIO
#define TL_S4_OPT_DISP_PRIO 0
#endif
#ifndef TL_S4_OPT_DISP_PIPE
#define TL_S4_OPT_DISP_PIPE 0
#endif
#ifndef TL_S4_OPT_W1_PRELOAD
#define TL_S4_OPT_W1_PRELOAD 0
#endif
#ifndef TL_S4_OPT_META_URMA
#define TL_S4_OPT_META_URMA 0
#endif
#ifndef TL_S4_EARLY_SHARED_L2
#define TL_S4_EARLY_SHARED_L2 0
#endif
#ifndef TL_S4_RMS_SENTINEL_HALF_DB
#define TL_S4_RMS_SENTINEL_HALF_DB 1
#endif
#ifndef TL_S4_TRACE_OFFSET
#define TL_S4_TRACE_OFFSET 0ull
#endif
#ifndef TL_S4_SIM_META_DELAY_CYCLES
#define TL_S4_SIM_META_DELAY_CYCLES 0ull
#endif
#ifndef TL_S4_SIM_PULL_DELAY_CYCLES
#define TL_S4_SIM_PULL_DELAY_CYCLES 0ull
#endif
#ifndef TL_S4_SIM_PUSH_DELAY_CYCLES
#define TL_S4_SIM_PUSH_DELAY_CYCLES 0ull
#endif
#ifndef TL_S4_SIM_TAIL_DELAY_CYCLES
#define TL_S4_SIM_TAIL_DELAY_CYCLES 0ull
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
inline constexpr uint32_t kJettyCacheBytesPerCore = 3200;
inline constexpr uint16_t kCombineSentinelBF16 = 0xffffu;
inline constexpr uint32_t kCombineSentinelU32 = 0xffffffffu;
inline constexpr uint64_t kCombineSentinelU64 = 0xffffffffffffffffull;
inline constexpr uint32_t kSentinelStatusBytes = 256;
inline constexpr uint32_t kSentinelHeaderBytes = 2 * kSentinelStatusBytes;
// 12 pending slots (768 tokens/rank across 64 AIVs) keeps sentinel header + pending metadata <= 3,968 B,
// unlocking 2-stage double-buffered full-row preload (2 * 9 * 7168 * 2B = 258,048 B <= 258,176 B) for H=7168, K=8+1!
inline constexpr uint32_t kCombinePendingWindow = 12;
inline constexpr uint32_t kCombineWqeRows = 64;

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
inline constexpr bool kUseSentinelCombine = (TL_S4_USE_SENTINEL != 0);
inline constexpr bool kCombineUrma = (TL_S4_COMBINE_URMA != 0);
inline constexpr bool kDispatchUrma = (TL_S4_DISPATCH_URMA != 0);
inline constexpr uint32_t kDispatchUrmaExperts = static_cast<uint32_t>(TL_S4_DISPATCH_URMA_EXPERTS);
inline constexpr bool kSoftClamp = (TL_S4_SOFT_CLAMP != 0);
inline constexpr bool kSentinel = kLowLatency && kUseSentinelCombine;
static_assert(!kCombineUrma || kSentinel, "TL_S4_COMBINE_URMA requires TL_S4_LOW_LATENCY and TL_S4_USE_SENTINEL");
static_assert(!kDispatchUrma || (kCombineUrma && TL_S4_NUM_RANKS <= 64),
              "TL_S4_DISPATCH_URMA requires TL_S4_COMBINE_URMA and TL_S4_NUM_RANKS <= 64");
static_assert(!kDispatchUrma || kDispatchUrmaExperts <= (TL_S4_NUM_EXPERTS / TL_S4_NUM_RANKS),
              "TL_S4_DISPATCH_URMA_EXPERTS must be <= experts per rank");
inline constexpr bool kEarlySharedL2 = (TL_S4_EARLY_SHARED_L2 != 0) && kLowLatency && (TL_S4_NUM_SHARED_EXPERTS > 0);
inline constexpr bool kRmsSentinelHalfDb = (TL_S4_RMS_SENTINEL_HALF_DB != 0);
inline constexpr bool kOptTailComb = (TL_S4_OPT_TAIL_COMB != 0);
inline constexpr bool kOptReduceSteal = (TL_S4_OPT_REDUCE_STEAL != 0);
inline constexpr bool kOptHybridShardedReduce = (TL_S4_OPT_HYBRID_SHARDED_REDUCE != 0);
inline constexpr bool kOptScalarDispPub = (TL_S4_OPT_SCALAR_DISP_PUB != 0);
inline constexpr uint32_t kOptCoopDispAiv0 = static_cast<uint32_t>(TL_S4_OPT_COOP_DISP_AIV0);
inline constexpr uint32_t kOptCoopDispBlks = static_cast<uint32_t>(TL_S4_OPT_COOP_DISP_BLKS);
static_assert(kOptCoopDispAiv0 <= kNumAICores, "TL_S4_OPT_COOP_DISP_AIV0 must be <= kNumAICores");
inline constexpr bool kOptDispPrio = (TL_S4_OPT_DISP_PRIO != 0);
inline constexpr bool kOptDispPipe = (TL_S4_OPT_DISP_PIPE != 0);
inline constexpr bool kOptCoopW1Preload =
    (TL_S4_OPT_COOP_W1_PRELOAD != 0) && kLowLatency && (kOptCoopDispAiv0 > 0u);
inline constexpr bool kMetaUrmaEnabled = (TL_S4_OPT_META_URMA != 0);
inline constexpr uint32_t kMetaChunkBytes = 512u;
inline constexpr uint32_t kMetaHeaderBytes = 64u;
inline constexpr uint32_t kMetaChunk0Cap = (kMetaChunkBytes - kMetaHeaderBytes - sizeof(uint64_t)) / sizeof(uint64_t);  // 55
inline constexpr uint32_t kMetaChunkNCap = (kMetaChunkBytes - sizeof(uint64_t)) / sizeof(uint64_t);                    // 63
inline constexpr uint32_t kMetaMaxLocalExperts = 12u;
inline constexpr uint32_t kStreamE0CursorIdx = kNumMaxRanks - 2u;
inline constexpr uint32_t kStreamE0DoneIdx = kNumMaxRanks - 1u;
inline constexpr uint64_t kTraceOffset = static_cast<uint64_t>(TL_S4_TRACE_OFFSET);
inline constexpr uint64_t kSimMetaDelayCycles = static_cast<uint64_t>(TL_S4_SIM_META_DELAY_CYCLES);
inline constexpr uint64_t kSimPullDelayCycles = static_cast<uint64_t>(TL_S4_SIM_PULL_DELAY_CYCLES);
inline constexpr uint64_t kSimPushDelayCycles = static_cast<uint64_t>(TL_S4_SIM_PUSH_DELAY_CYCLES);
inline constexpr uint64_t kSimTailDelayCycles = static_cast<uint64_t>(TL_S4_SIM_TAIL_DELAY_CYCLES);

__aicore__ __forceinline__ void trace_stamp(__gm__ uint8_t* buffer, uint32_t core_idx, uint32_t slot) {
    if constexpr (kTraceOffset != 0) {
        auto* dst = reinterpret_cast<__gm__ uint64_t*>(buffer + kTraceOffset) + static_cast<uint64_t>(core_idx) * 16u + slot;
        asc_store_dev(dst, asc_get_system_cycle());
    }
}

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

inline constexpr PipeEvent<PIPE_MTE3, PIPE_V> kSentinelUBReady{3};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE3> kSentinelFillDone{3};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_V> kSentinelLoaded{4};
inline constexpr PipeEvent<PIPE_V, PIPE_S> kSentinelChecked{5};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kTokenMetaUBEmpty{3};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_S> kTokenMetaFull{1};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_S> kTailProbeFull{3};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCombineWqeDone{7};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_S> kJettyCacheLoad{2};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_S> kJettyCacheStore{4};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kDispatchPackFull{4};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_S> kDispatchPullProbe{4};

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
    uint32_t fast_slots = aligned(
        num_max_tokens_per_rank < kNumFastSrcSlotsPerExpert ? num_max_tokens_per_rank : kNumFastSrcSlotsPerExpert,
        uint32_t{kL2SectorBytes / sizeof(uint64_t)});
    uint64_t required_fast_bank = static_cast<uint64_t>(num_experts) * fast_slots;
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
    uint64_t epoch, num_experts, metadata_end, prev_tokens;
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
    uint64_t fast_bank_elems;

    uint64_t next_offset = 0;
    Buffer<uint64_t, kL2SectorBytes> dispatch_epoch{next_offset, 1};
    Buffer<RetiredState, kL2SectorBytes> retired{next_offset, 1};
    Buffer<uint64_t, kL2SectorBytes> combine_ready_prefix{next_offset, kNumMaxRanks};
    Buffer<uint32_t> expert_recv_count{next_offset, 2 * kNumMaxExperts};
    Buffer<uint32_t> expert_recv_stats{next_offset, kNumMaxExperts};
    Buffer<uint64_t> fast_src_metadata{next_offset, 2 * fast_bank_elems, kNumBufferAlignmentBytes};
    Buffer<uint32_t> routed_m_block_count{next_offset, 1, kL2SectorBytes};
    Buffer<uint8_t> urma_jetty_cache{next_offset, static_cast<uint64_t>(kNumAICores) * kJettyCacheBytesPerCore, kNumBufferAlignmentBytes};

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

    uint64_t combine_bank_elems = static_cast<uint64_t>(config.num_topk) * config.num_max_tokens_per_rank * config.hidden;
    uint64_t combine_elems = 2 * combine_bank_elems;
    Buffer<bfloat16_t> combine_input{next_offset, combine_elems, kNumBufferAlignmentBytes};
    Buffer<bfloat16_t> shared_output{
        next_offset,
        config.num_shared_experts > 0 ? static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.hidden : 0,
        kNumBufferAlignmentBytes};

    FP8Buffer shared_l2_acts{next_offset, config.num_shared_experts > 0 ? config.num_padded_shared_rows : 0, config.shared_intermediate_hidden};

    Buffer<uint32_t> token_dst_metadata{
        next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes};

#if TL_S4_DISPATCH_URMA
    static constexpr uint32_t kDispatchSentinelChunkBytes = 512u;
    static constexpr uint32_t kDispatchNumBanks = 3u;
    uint32_t dispatch_row_bytes = aligned(
        config.hidden + config.num_input_sf_pairs * static_cast<uint32_t>(sizeof(int16_t)) + kDataBlockBytes,
        kDispatchSentinelChunkBytes);
    Buffer<uint8_t> dispatch_urma_send{
        next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * dispatch_row_bytes, kNumBufferAlignmentBytes};
    Buffer<uint8_t> dispatch_urma_recv{
        next_offset,
        static_cast<uint64_t>(kDispatchNumBanks) * config.num_ranks * config.num_max_tokens_per_rank * dispatch_row_bytes,
        kNumBufferAlignmentBytes};
#endif

#if TL_S4_OPT_META_URMA
    static constexpr uint32_t kMetaNumBanks = 2u;
    uint32_t meta_max_peer_routes =
        config.num_max_tokens_per_rank *
        ((config.num_topk < (config.num_experts / config.num_ranks)) ? config.num_topk : (config.num_experts / config.num_ranks));
    uint32_t meta_max_chunks =
        meta_max_peer_routes <= kMetaChunk0Cap
            ? 1u
            : (1u + cdiv(meta_max_peer_routes - kMetaChunk0Cap, kMetaChunkNCap));
    uint32_t meta_slot_bytes = meta_max_chunks * kMetaChunkBytes;
    Buffer<uint8_t> meta_urma_send{
        next_offset, static_cast<uint64_t>(config.num_ranks) * meta_slot_bytes, kNumBufferAlignmentBytes};
    Buffer<uint8_t> meta_urma_recv{
        next_offset, static_cast<uint64_t>(kMetaNumBanks) * config.num_ranks * meta_slot_bytes, kNumBufferAlignmentBytes};
    Buffer<uint64_t, kL2SectorBytes> meta_pack_ready{next_offset, config.num_ranks};
#endif

    uint64_t num_aligned_bytes = aligned(next_offset, uint64_t{2 * 1024 * 1024});

    constexpr __aicore__ Workspace(Config cfg)
        : config(cfg),
          num_max_progress_blocks(cfg.get_num_max_progress_blocks()),
          fast_bank_elems(cfg.required_fast_bank) {}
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

#ifdef TL_S4_EXPECTED_WS_BYTES
static_assert(kWs.num_aligned_bytes == static_cast<uint64_t>(TL_S4_EXPECTED_WS_BYTES),
              "Workspace byte size mismatch between Python Stage4WorkspaceLayout and C++ kWs");
#endif

inline constexpr bool kHasRMSNorm = (TL_S4_HAS_RMS_NORM != 0);
inline constexpr bool kHasSharedExperts = (kWs.config.num_shared_experts > 0);
inline constexpr uint32_t kNumCombineInputs = kWs.config.num_topk + (kHasSharedExperts ? 1u : 0u);
inline constexpr bool kSGLangSharedExpert = (TL_S4_SGLANG_SHARED != 0);
inline constexpr float kSGLangRoutedScale =
    __builtin_bit_cast(float, static_cast<uint32_t>(TL_S4_SGLANG_ROUTED_SCALE_BITS));
static_assert(!kSGLangSharedExpert || (kHasSharedExperts && !kHasRMSNorm),
              "TL_S4_SGLANG_SHARED requires shared experts and no RMSNorm");

inline constexpr bool kOptStreamE0 =
    (TL_S4_OPT_STREAM_E0 != 0) && (TL_S4_OPT_META != 0) && kLowLatency && (kWs.config.num_ranks <= 64u) &&
    (static_cast<uint64_t>(kWs.config.num_ranks) * kWs.config.num_max_tokens_per_rank <=
     static_cast<uint64_t>(kWs.config.get_num_ring_blocks()) * BLOCK_M);
inline constexpr uint32_t kLocalN1BlksPerDomain = kWs.config.get_num_linear1_n_blocks() / kNumLocalityDomains;
inline constexpr uint32_t kNumNonE0Wave1Cores = (kLocalN1BlksPerDomain < kNumAICoresPerDomain)
    ? (kNumLocalityDomains * (kNumAICoresPerDomain - kLocalN1BlksPerDomain))
    : 0u;
inline constexpr bool kOptEarlyE0 =
    (TL_S4_OPT_EARLY_E0 != 0) && kOptStreamE0 &&
    (kWs.config.num_experts / kWs.config.num_ranks > 1u) &&
    (kNumNonE0Wave1Cores > 0u) &&
    (kWs.config.num_max_tokens_per_rank <= BLOCK_M);
inline constexpr bool kOptW1Preload =
    (TL_S4_OPT_W1_PRELOAD != 0) && !kOptEarlyE0 && !kOptStreamE0 && (TL_S4_OPT_META != 0) && kLowLatency &&
    (kWs.config.num_experts / kWs.config.num_ranks > 1u) &&
    (kNumNonE0Wave1Cores > 0u) &&
    (kWs.config.num_max_tokens_per_rank <= BLOCK_M);
inline constexpr bool kOptMetaUrma =
    (TL_S4_OPT_META_URMA != 0) && !kOptStreamE0 && (TL_S4_OPT_META != 0) && kLowLatency && kSentinel &&
    (kWs.config.num_ranks <= 64u) &&
    (kWs.config.num_experts / kWs.config.num_ranks <= kMetaMaxLocalExperts) &&
    (static_cast<uint64_t>(kWs.config.num_max_tokens_per_rank) * kWs.config.num_topk <= 2048ull);

inline __aicore__ __forceinline__ uint32_t meta_record_byte_offset(uint32_t rec_idx) {
    if (rec_idx < kMetaChunk0Cap) {
        return kMetaHeaderBytes + rec_idx * static_cast<uint32_t>(sizeof(uint64_t));
    }
    const uint32_t rem = rec_idx - kMetaChunk0Cap;
    return (1u + rem / kMetaChunkNCap) * kMetaChunkBytes + (rem % kMetaChunkNCap) * static_cast<uint32_t>(sizeof(uint64_t));
}

__simt_callee__ __aicore__ constexpr __attribute__((always_inline)) uint32_t meta_record_byte_offset_simt(uint32_t rec_idx) {
    if (rec_idx < kMetaChunk0Cap) {
        return kMetaHeaderBytes + rec_idx * static_cast<uint32_t>(sizeof(uint64_t));
    }
    const uint32_t rem = rec_idx - kMetaChunk0Cap;
    return (1u + rem / kMetaChunkNCap) * kMetaChunkBytes + (rem % kMetaChunkNCap) * static_cast<uint32_t>(sizeof(uint64_t));
}

inline __aicore__ __forceinline__ uint32_t early_e0_wave1_slot(
    uint32_t core_idx, uint32_t num_tokens) {
    const uint32_t sh_m_blks = (kHasSharedExperts && num_tokens > 0u) ? 1u : 0u;
    const uint32_t phase_off0 =
        (sh_m_blks * (kWs.config.get_num_shared_linear1_n_blocks() / kNumLocalityDomains)) % kNumAICoresPerDomain;
    return ((core_idx % kNumAICoresPerDomain) + kNumAICoresPerDomain - phase_off0) % kNumAICoresPerDomain;
}

__simt_callee__ __aicore__ constexpr __attribute__((always_inline)) uint32_t early_e0_wave1_slot_simt(
    uint32_t core_idx, uint32_t num_tokens) {
    const uint32_t sh_m_blks = (kHasSharedExperts && num_tokens > 0u) ? 1u : 0u;
    const uint32_t phase_off0 =
        (sh_m_blks * (kWs.config.get_num_shared_linear1_n_blocks() / kNumLocalityDomains)) % kNumAICoresPerDomain;
    return ((core_idx % kNumAICoresPerDomain) + kNumAICoresPerDomain - phase_off0) % kNumAICoresPerDomain;
}

__simt_callee__ __aicore__ constexpr __attribute__((always_inline)) uint32_t early_e0_agg_idx_simt(
    uint32_t core_idx, uint32_t slot) {
    const uint32_t domain_idx = core_idx / kNumAICoresPerDomain;
    return domain_idx * (kNumAICoresPerDomain - kLocalN1BlksPerDomain) + (slot - kLocalN1BlksPerDomain);
}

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
    }, [&]() __aicore__ {
        uint32_t completed = 0;
        for (uint32_t shard_idx = 0; shard_idx < kNumProgressShards; ++shard_idx) {
            completed += asc_load_dev(kWs.progress.blocks.get_ptr<uint8_t>(
                buffer, kWs.config.get_progress_idx(stage, progress_slot_idx, shard_idx, kWs.num_max_progress_blocks)));
        }
        __asc_aicore::printf("TL MegaMoE S4 wait_for_block timeout: rank=%u core=%u stage=%u slot=%u got=%u exp=%u\n",
                             rank_idx, static_cast<uint32_t>(block_idx), static_cast<uint32_t>(stage),
                             progress_slot_idx, completed, num_expected_completions);
    });
}

#if TL_S4_COMBINE_URMA
// ===========================================================================
// 3b. URMA UBC_CTP Jetty & CQ Drain (1:1 with DeepGEMM-Ascend urma.hpp)
// ===========================================================================
namespace urma {

// Exact AICore HCOMM POD ABI from CANN 9.3 hcomm_inner_def.h (natural alignment, NOT aicpu pack(4)).
struct CommAbiHeader {
    uint32_t version;
    uint32_t magicWord;
    uint32_t size;
    uint32_t reserved;
};

struct ProtectionInfo {
    int32_t type;
    union {
        struct {
            uint32_t lkey;
            uint32_t rkey;
        } roce;
        struct {
            uint32_t tokenId;
            uint32_t tokenValue;
        } ub;
        uint8_t raws[24];
    } memInfo;
};

struct RegedBufferEntity {
    int32_t type;
    union {
        struct {
            uint64_t addr;
            uint64_t size;
        } ipc;
        struct {
            uint64_t addr;
            uint64_t size;
            ProtectionInfo protectionInfo;
        } rma;
        uint8_t raws[56];
    } bufferInfo;
};

struct SqContext {
    int32_t type;
    union {
        struct {
            uint64_t sqVa;
            uint64_t headAddr;
            uint64_t tailAddr;
            uint64_t dbVa;
            uint32_t jfsID;
            uint32_t wqeSize;
            uint32_t sqDepth;
            uint32_t tpID;
            uint8_t remoteEID[16];
        } ubJfs;
        uint8_t raws[120];
    } contextInfo;
};

struct CqContext {
    int32_t type;
    union {
        struct {
            uint64_t scqVa;
            uint64_t headAddr;
            uint64_t tailAddr;
            uint64_t dbVa;
            uint32_t jfcID;
            uint32_t cqeSize;
            uint32_t cqDepth;
        } ubJfc;
        uint8_t raws[120];
    } contextInfo;
};

struct ChannelEntity {
    CommAbiHeader abiHeader;
    int32_t engine;
    int32_t protocol;
    uint32_t localNotifyNum;
    uint32_t remoteNotifyNum;
    uint32_t localBufferNum;
    uint32_t remoteBufferNum;
    uint32_t sqNum;
    uint32_t cqNum;
    uint64_t localNotifyAddr;
    uint64_t remoteNotifyAddr;
    uint64_t localBufferAddr;
    uint64_t remoteBufferAddr;
    uint64_t sqContextAddr;
    uint64_t cqContextAddr;
    uint32_t sqHead;
    uint32_t sqTail;
    uint32_t cqHead;
    uint32_t cqTail;
    uint8_t reserve[144];
};

static_assert(sizeof(RegedBufferEntity) == 64, "AICore RegedBufferEntity ABI mismatch");
static_assert(sizeof(SqContext) == 128, "AICore SqContext ABI mismatch");
static_assert(sizeof(CqContext) == 128, "AICore CqContext ABI mismatch");
static_assert(sizeof(ChannelEntity) == 256, "AICore ChannelEntity ABI mismatch");
static_assert(__builtin_offsetof(RegedBufferEntity, bufferInfo) == 8, "RegedBufferEntity offset mismatch");
static_assert(__builtin_offsetof(SqContext, contextInfo) == 8, "SqContext offset mismatch");
static_assert(__builtin_offsetof(CqContext, contextInfo) == 8, "CqContext offset mismatch");
static_assert(__builtin_offsetof(ChannelEntity, remoteBufferNum) == 36, "ChannelEntity remoteBufferNum offset mismatch");
static_assert(__builtin_offsetof(ChannelEntity, sqNum) == 40, "ChannelEntity sqNum offset mismatch");
static_assert(__builtin_offsetof(ChannelEntity, cqNum) == 44, "ChannelEntity cqNum offset mismatch");
static_assert(__builtin_offsetof(ChannelEntity, remoteBufferAddr) == 72, "ChannelEntity remoteBufferAddr offset mismatch");
static_assert(__builtin_offsetof(ChannelEntity, sqContextAddr) == 80, "ChannelEntity sqContextAddr offset mismatch");
static_assert(__builtin_offsetof(ChannelEntity, cqContextAddr) == 88, "ChannelEntity cqContextAddr offset mismatch");

inline constexpr uint32_t kCombineNumLanes = 2;
inline constexpr uint32_t kNumWQEBBBytes = 64;
inline constexpr uint64_t kWriteHeader = 0x0000030030010000ULL;
inline constexpr uint64_t kNopHeader = 0x0000110000000000ULL;

__aicore__ constexpr uint32_t combine_num_lanes(uint32_t num_ranks) {
    return (num_ranks == 32u || num_ranks == 64u) ? kCombineNumLanes : 1u;
}

__aicore__ constexpr uint32_t combine_lane(uint32_t core, uint32_t rank, uint32_t num_ranks) {
    return (combine_num_lanes(num_ranks) == kCombineNumLanes && (core % 4u) == (rank % 4u)) ? 1u : 0u;
}

__aicore__ constexpr uint32_t combine_lane_table_offset(uint32_t lane, uint32_t num_owners, uint32_t num_ranks) {
    return lane * (num_owners + num_ranks);
}

struct Peer {
    uint64_t tp_token, eid[2], token_value, base, size;
};

template <uint32_t kNumRanks>
struct State {
    uint64_t cached_channels;
    uint64_t sq, sq_head, sq_doorbell, sq_tail;
    uint64_t cq, cq_tail, cq_doorbell;
    uint32_t sq_depth, cq_depth, cqe_bytes;
    uint32_t head, committed_head, start_head, completions;
    uint32_t completed;
    Peer peers[kNumRanks];
};

struct DrainState {
    uint64_t cq, cq_tail, cq_doorbell, sq_tail;
    uint32_t sq_depth, cq_depth, cqe_bytes;
    uint32_t completed, completions;

    template <uint32_t kNumRanks>
    static __aicore__ __forceinline__ DrainState capture(const __ubuf__ State<kNumRanks>* state) {
        return {
            state->cq, state->cq_tail, state->cq_doorbell, state->sq_tail,
            state->sq_depth, state->cq_depth, state->cqe_bytes,
            state->completed, state->completions,
        };
    }

    __aicore__ __forceinline__ bool poll_ready() {
        if (completed == completions) {
            return true;
        }
        const auto sq_tail_ptr = reinterpret_cast<__gm__ uint32_t*>(sq_tail);
        uint32_t cur_sq_tail = 0;
        bool drained = false;
        while (completed != completions) {
            const uint32_t tail = completed;
            const auto cqe = reinterpret_cast<__gm__ uint32_t*>(
                cq + static_cast<uint64_t>(tail & (cq_depth - 1u)) * cqe_bytes);
            const uint32_t header = asc_load_dev(cqe);
            if (((header >> 2) & 1u) == ((tail & cq_depth) != 0u)) {
                break;
            }
            assert((header >> 16) == 0u);
            if (!drained) {
                cur_sq_tail = asc_load_dev(sq_tail_ptr);
                drained = true;
            }
            const uint32_t completed_slot = asc_load_dev(cqe + 1) & (sq_depth - 1u);
            cur_sq_tail = cur_sq_tail + ((completed_slot - cur_sq_tail) & (sq_depth - 1u)) + 1u;
            ++completed;
        }
        if (drained) {
            asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(cq_tail), completed);
            asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(cq_doorbell), completed & 0x00ffffffu);
            asc_store_dev(sq_tail_ptr, cur_sq_tail);
        }
        return completed == completions;
    }
};

struct JettyCtrl {
    uint32_t stage_idx = 0;
    uint32_t stage_head = 0;
    uint32_t num_written_wqes = 0;
    uint32_t has_nop = 0;
    uint32_t initial_head = 0;
    uint32_t num_nop_wqes = 0;
    uint32_t has_unsignaled = 0;
    uint32_t batch_rows = 64;
    uint32_t overlap_rows = 1;
};

template <uint32_t kNumRanks, uint32_t kNumWQEPerStage>
struct JettyView {
    __ubuf__ State<kNumRanks>* state;
    __ubuf__ uint64_t* wqe_stages;
    JettyCtrl& ctrl;
    uint32_t rank_idx;

    __aicore__ void init(__gm__ void* channels, uint32_t core_idx, __gm__ uint8_t* cache_gm) {
        if constexpr (kNumRanks > 1) {
            notify<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
        }
        ctrl.stage_idx = 0;
        ctrl.stage_head = 0;
        ctrl.num_written_wqes = 0;
        ctrl.has_nop = 0;
        ctrl.num_nop_wqes = 0;
        ctrl.has_unsignaled = 0;
        if constexpr (kNumRanks == 1) {
            state->head = state->committed_head = state->start_head = 0;
            state->completions = state->completed = 0;
            ctrl.initial_head = 0;
            return;
        }
        assert(channels != nullptr);
        constexpr uint32_t kCacheCopyBytes = aligned(static_cast<uint32_t>(sizeof(State<kNumRanks>)), kDataBlockBytes);
        const uint64_t cache_tag = reinterpret_cast<uint64_t>(channels) ^
                                   (static_cast<uint64_t>(rank_idx) << 48) ^
                                   (static_cast<uint64_t>(kNumRanks) << 36) ^
                                   (static_cast<uint64_t>(core_idx) << 24) ^
                                   0x5a5a000000000001ull;
        const bool cache_hit = (cache_gm != nullptr) &&
                               (asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(cache_gm)) == cache_tag);
        if (cache_hit) {
            copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(state), cache_gm, 1, kCacheCopyBytes, kCacheCopyBytes,
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_S>(kJettyCacheLoad);
        }
        // Initialize reusable NOP template in last WQE slot of stage 0
        const auto nop = wqe_stages + static_cast<uint64_t>(kNumWQEPerStage - 1u) * kNumWQEBBBytes / sizeof(uint64_t);
        nop[0] = kNopHeader | (5ULL << 16) | (1ULL << 19) | (1ULL << 21);
        #pragma unroll
        for (uint32_t w = 1; w < kNumWQEBBBytes / sizeof(uint64_t); ++w) {
            nop[w] = 0;
        }
        if (cache_hit) {
            wait<PIPE_MTE2, PIPE_S>(kJettyCacheLoad);
            const auto packed_head = asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(state->sq_head));
            state->head = state->committed_head = state->start_head = static_cast<uint32_t>(packed_head);
            state->completions = static_cast<uint32_t>(packed_head >> 32);
            state->completed = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(state->cq_tail));
            ctrl.initial_head = state->head;
            return;
        }
        state->cached_channels = 0;
        const auto lane = combine_lane(core_idx, rank_idx, kNumRanks);
        const auto table = static_cast<__gm__ uint64_t*>(channels) +
                           combine_lane_table_offset(lane, kNumAICores, kNumRanks);
        const auto channel = reinterpret_cast<__gm__ const ChannelEntity*>(asc_load_dev(table + core_idx));
        assert(channel->sqNum > 0 && channel->cqNum > 0);
        const auto* sq = &reinterpret_cast<__gm__ const SqContext*>(channel->sqContextAddr)[0].contextInfo.ubJfs;
        const auto* cq = &reinterpret_cast<__gm__ const CqContext*>(channel->cqContextAddr)[0].contextInfo.ubJfc;
        state->sq = sq->sqVa;
        state->sq_head = sq->headAddr;
        state->sq_doorbell = sq->dbVa;
        state->sq_tail = sq->tailAddr;
        state->cq = cq->scqVa;
        state->cq_tail = cq->tailAddr;
        state->cq_doorbell = cq->dbVa;
        state->sq_depth = sq->sqDepth;
        state->cq_depth = cq->cqDepth;
        state->cqe_bytes = cq->cqeSize;
        assert(sq->wqeSize == kNumWQEBBBytes);
        assert(state->sq_depth > 4 && (state->sq_depth & (state->sq_depth - 1u)) == 0);
        assert(state->cq_depth > 0 && (state->cq_depth & (state->cq_depth - 1u)) == 0);
        const auto packed_head = asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(state->sq_head));
        state->head = state->committed_head = state->start_head = static_cast<uint32_t>(packed_head);
        state->completions = static_cast<uint32_t>(packed_head >> 32);
        state->completed = asc_load_dev(reinterpret_cast<__gm__ uint32_t*>(state->cq_tail));
        ctrl.initial_head = state->head;

        for (uint32_t peer_idx = 0; peer_idx < kNumRanks; ++peer_idx) {
            auto& peer = state->peers[peer_idx];
            const auto handle = asc_load_dev(table + kNumAICores + peer_idx);
            peer.size = 0;
            if (handle == 0) {
                continue;
            }
            const auto peer_channel = reinterpret_cast<__gm__ const ChannelEntity*>(handle);
            assert(peer_channel->remoteBufferNum == 1);
            const auto* remote = &reinterpret_cast<__gm__ const RegedBufferEntity*>(
                peer_channel->remoteBufferAddr)[0].bufferInfo.rma;
            const auto* context = &reinterpret_cast<__gm__ const SqContext*>(
                peer_channel->sqContextAddr)[0].contextInfo.ubJfs;
            assert(remote->addr != 0 && remote->size != 0);
            peer.tp_token = static_cast<uint64_t>(context->tpID) | (1ULL << 24) |
                            (static_cast<uint64_t>(remote->protectionInfo.memInfo.ub.tokenId) << 32);
            peer.token_value = remote->protectionInfo.memInfo.ub.tokenValue;
            peer.base = remote->addr;
            peer.size = remote->size;
            peer.eid[0] = peer.eid[1] = 0;
            for (uint32_t b = 0; b < 8; ++b) {
                peer.eid[0] |= static_cast<uint64_t>(context->remoteEID[b]) << (8 * b);
                peer.eid[1] |= static_cast<uint64_t>(context->remoteEID[b + 8]) << (8 * b);
            }
        }
        if (cache_gm != nullptr) {
            asc_sync_data_barrier(DSB_UB);
            copy_ub_to_gm(cache_gm, reinterpret_cast<__ubuf__ uint8_t*>(state), 1, kCacheCopyBytes, kCacheCopyBytes,
                          asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE3, PIPE_S>(kJettyCacheStore);
            wait<PIPE_MTE3, PIPE_S>(kJettyCacheStore);
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(cache_gm), cache_tag);
            asc_sync_data_barrier(DSB_DDR);
        }
    }

    __aicore__ bool has_peer(uint32_t peer_idx) const {
        return state->peers[peer_idx].size != 0;
    }

    __aicore__ void begin_stage(uint32_t head) {
        if constexpr (kNumRanks > 1) {
            wait<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
        }
        ctrl.stage_head = head;
        ctrl.num_written_wqes = 0;
        ctrl.has_nop = 0;
    }

    __aicore__ uint32_t write_at(uint32_t head, uint32_t peer_idx, uint64_t dst_offset, __gm__ const void* src, uint32_t num_bytes) {
        const auto& peer = state->peers[peer_idx];
        const auto wqe = wqe_stages + static_cast<uint64_t>(ctrl.num_written_wqes) * kNumWQEBBBytes / sizeof(uint64_t);
        const uint32_t slot_idx = head & (state->sq_depth - 1u);
        const uint64_t owner = static_cast<uint64_t>((head & state->sq_depth) == 0u) << 31;
        wqe[0] = kWriteHeader | owner | slot_idx;
        wqe[1] = peer.tp_token;
        wqe[2] = peer.eid[0];
        wqe[3] = peer.eid[1];
        wqe[4] = peer.token_value;
        wqe[5] = peer.base + dst_offset;
        wqe[6] = num_bytes;
        wqe[7] = reinterpret_cast<uint64_t>(src);
        ++ctrl.num_written_wqes;
        return head + 1u;
    }

    __aicore__ uint32_t append_checkpoint(uint32_t head) {
        if constexpr (kNumRanks == 1) {
            return head;
        }
        const auto wqe = wqe_stages + static_cast<uint64_t>(kNumWQEPerStage - 1u) * kNumWQEBBBytes / sizeof(uint64_t);
        const uint64_t position_mask = (1ULL << 31) | (state->sq_depth - 1u);
        const uint64_t owner = static_cast<uint64_t>((head & state->sq_depth) == 0u) << 31;
        wqe[0] = (wqe[0] & ~position_mask) | owner | (head & (state->sq_depth - 1u));
        ctrl.has_nop = 1;
        return head + 1u;
    }

    __aicore__ void checkpoint_last_write() {
        const auto wqe = wqe_stages + static_cast<uint64_t>(ctrl.num_written_wqes - 1u) * kNumWQEBBBytes / sizeof(uint64_t);
        wqe[0] |= (4ULL << 16) | (1ULL << 19) | (1ULL << 21);
        ++state->completions;
    }

    __aicore__ void advance_checkpoint() {
        state->head += (kNumRanks == 1) ? 0u : 1u;
        ++state->completions;
        if constexpr (kNumRanks == 1) {
            state->completed = state->completions;
        }
    }

    __aicore__ void flush_stage() {
        const uint32_t num_wqes = ctrl.num_written_wqes + ctrl.has_nop;
        if (num_wqes == 0) {
            if constexpr (kNumRanks > 1) {
                notify<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
            }
            return;
        }
        const auto src = reinterpret_cast<__ubuf__ uint8_t*>(wqe_stages);
        asc_sync_data_barrier(DSB_UB);
        if (ctrl.num_written_wqes != 0) {
            const uint32_t slot_idx = ctrl.stage_head & (state->sq_depth - 1u);
            const uint32_t num_first_wqes = s4_min(ctrl.num_written_wqes, state->sq_depth - slot_idx);
            const uint32_t num_first_bytes = num_first_wqes * kNumWQEBBBytes;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(state->sq + static_cast<uint64_t>(slot_idx) * kNumWQEBBBytes),
                src, 1, num_first_bytes, kWriteThroughShare, num_first_bytes, num_first_bytes);
            if (num_first_wqes < ctrl.num_written_wqes) {
                const uint32_t num_rem_bytes = (ctrl.num_written_wqes - num_first_wqes) * kNumWQEBBBytes;
                asc_copy_ub2gm_align(
                    reinterpret_cast<__gm__ uint8_t*>(state->sq), src + num_first_bytes,
                    1, num_rem_bytes, kWriteThroughShare, num_rem_bytes, num_rem_bytes);
            }
        }
        if (ctrl.has_nop) {
            const uint32_t slot_idx = (ctrl.stage_head + ctrl.num_written_wqes) & (state->sq_depth - 1u);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(state->sq + static_cast<uint64_t>(slot_idx) * kNumWQEBBBytes),
                src + static_cast<uint64_t>(kNumWQEPerStage - 1u) * kNumWQEBBBytes,
                1, kNumWQEBBBytes, kWriteThroughShare, kNumWQEBBBytes, kNumWQEBBBytes);
        }
        notify<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
        ctrl.num_written_wqes = 0;
        ctrl.has_nop = 0;
    }

    __aicore__ void commit() {
        if (kNumRanks == 1 || state->head == state->committed_head) {
            return;
        }
        asc_store_dev(reinterpret_cast<__gm__ uint64_t*>(state->sq_head),
                      static_cast<uint64_t>(state->head) | (static_cast<uint64_t>(state->completions) << 32));
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(state->sq_doorbell), state->head);
        state->committed_head = state->head;
    }

    __aicore__ uint32_t poll() {
        if (state->completed == state->completions) {
            return state->completed;
        }
        const uint32_t tail = state->completed;
        const auto cqe = reinterpret_cast<__gm__ uint32_t*>(
            state->cq + static_cast<uint64_t>(tail & (state->cq_depth - 1u)) * state->cqe_bytes);
        const uint32_t header = asc_load_dev(cqe);
        if (((header >> 2) & 1u) == ((tail & state->cq_depth) != 0u)) {
            return tail;
        }
        assert((header >> 16) == 0u);
        const auto sq_tail_ptr = reinterpret_cast<__gm__ uint32_t*>(state->sq_tail);
        const uint32_t sq_tail = asc_load_dev(sq_tail_ptr);
        const uint32_t completed_slot = asc_load_dev(cqe + 1) & (state->sq_depth - 1u);
        const uint32_t completed_head = sq_tail + ((completed_slot - sq_tail) & (state->sq_depth - 1u)) + 1u;
        ++state->completed;
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(state->cq_tail), state->completed);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(state->cq_doorbell), state->completed & 0x00ffffffu);
        asc_store_dev(sq_tail_ptr, completed_head);
        return state->completed;
    }

    __aicore__ void submit(bool signal = false) {
        if (ctrl.num_written_wqes == 0 && (!signal || !ctrl.has_unsignaled)) {
            return;
        }
        if (signal) {
            if (ctrl.num_written_wqes > 0 && !ctrl.has_unsignaled) {
                checkpoint_last_write();
            } else {
                if (ctrl.num_written_wqes == 0) {
                    begin_stage(state->head);
                }
                append_checkpoint(state->head);
                advance_checkpoint();
                if constexpr (kNumRanks > 1) {
                    ++ctrl.num_nop_wqes;
                }
            }
            ctrl.has_unsignaled = 0;
        } else {
            ctrl.has_unsignaled = 1;
        }
        flush_stage();
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        commit();
    }

    __aicore__ void retire() {
        wait_until([&]() __aicore__ { return poll() == state->completions; },
                   [&]() __aicore__ { print_local_timeout(rank_idx); });
        state->start_head = state->head;
    }
};

}  // namespace urma
#endif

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

// Dynamic wave-preserving LPT schedule table stored in unused `src_token_metadata` in kLowLatency mode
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

    alignas(32) __ubuf__ uint64_t ub_meta_bank[4];
    if constexpr (kSentinel) {
        if (thread_idx == 0) {
            const uint64_t next_ep = asc_ldcg(&kWs.retired.get_ptr(buffer)->epoch) + 1ull;
            ub_meta_bank[0] = next_ep & 1ull;
            ub_meta_bank[1] = next_ep;
        }
        asc_syncthreads();
    }
    const uint64_t meta_bank = kSentinel ? ub_meta_bank[0] : 0ull;
    const uint64_t epoch_val = kSentinel ? ub_meta_bank[1] : 1ull;

    if (core_idx < num_metadata_cores) {
        uint64_t next_epoch = 0;
        const uint32_t expert_begin = core_idx * kConfig.num_experts / num_metadata_cores;
        const uint32_t expert_end = (core_idx + 1) * kConfig.num_experts / num_metadata_cores;
        const auto expert_token_topk_idx = kWs.expert_token_topk_idx.get_ptr(buffer);
        __ubuf__ uint32_t ub_expert_send_count[kConfig.num_experts];
#if TL_S4_OPT_META
        constexpr uint32_t kMaxUbHits = 2048u;
        alignas(32) __ubuf__ uint32_t ub_hit_count[8];
        alignas(32) __ubuf__ uint64_t ub_hit_pack[kMaxUbHits];
        const bool use_ub_hits = kLowLatency && (num_tokens * kConfig.num_topk <= kMaxUbHits);
        if (thread_idx == 0) {
            ub_hit_count[0] = 0;
        }
#endif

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
#if TL_S4_OPT_META
            const uint32_t total_routes = num_tokens * kConfig.num_topk;
            const bool offload_dst_meta = (kNumExpertsPerRank < num_metadata_cores);
            const uint32_t dst_meta_workers = offload_dst_meta ? (num_metadata_cores - kNumExpertsPerRank) : 1u;
            const uint32_t dst_meta_begin = offload_dst_meta
                ? ((core_idx >= kNumExpertsPerRank) ? ((core_idx - kNumExpertsPerRank) * total_routes / dst_meta_workers) : 0u)
                : 0u;
            const uint32_t dst_meta_end = offload_dst_meta
                ? ((core_idx >= kNumExpertsPerRank) ? ((core_idx - kNumExpertsPerRank + 1u) * total_routes / dst_meta_workers) : 0u)
                : ((core_idx == 0) ? total_routes : 0u);
            const bool defer_dst_meta = (kOptStreamE0 || kOptMetaUrma) && use_ub_hits;
#endif
            for (uint32_t token_topk_idx = thread_idx - kNumThreadsPerWarp;
                 token_topk_idx < num_tokens * kConfig.num_topk;
                 token_topk_idx += kNumDispatchThreads - kNumThreadsPerWarp) {
                const auto expert_idx = *kWs.input.topk_idx.get_ptr<uint32_t>(buffer, token_topk_idx);
#if TL_S4_OPT_META
                if (!defer_dst_meta && token_topk_idx >= dst_meta_begin && token_topk_idx < dst_meta_end) {
                    *kWs.token_dst_metadata.get_ptr(buffer, token_topk_idx) =
                        expert_idx == ~uint32_t{0} ? ~uint32_t{0}
                                                   : ((expert_idx / kNumExpertsPerRank) << 24) | 0x00ffffffu;
                }
#else
                if (core_idx == 0) {
                    *kWs.token_dst_metadata.get_ptr(buffer, token_topk_idx) =
                        expert_idx == ~uint32_t{0} ? ~uint32_t{0}
                                                   : ((expert_idx / kNumExpertsPerRank) << 24) | 0x00ffffffu;
                }
#endif
                if (expert_idx < expert_begin || expert_idx >= expert_end) {
                    continue;
                }
                const uint32_t slot_idx = asc_atomic_add(ub_expert_send_count + expert_idx, 1u);
#if TL_S4_OPT_META
                if (use_ub_hits) {
                    const uint32_t hit_idx = asc_atomic_add(ub_hit_count, 1u);
                    ub_hit_pack[hit_idx] = (static_cast<uint64_t>(expert_idx) << 48) |
                                           (static_cast<uint64_t>(slot_idx) << 32) |
                                           static_cast<uint64_t>(token_topk_idx);
                } else {
                    expert_token_topk_idx[static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert + slot_idx] =
                        token_topk_idx;
                }
#else
                expert_token_topk_idx[static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert + slot_idx] =
                    token_topk_idx;
#endif
            }
        }
#if TL_S4_OPT_META
        if (!use_ub_hits || (!kOptStreamE0 && !kOptMetaUrma && kNumExpertsPerRank < num_metadata_cores && core_idx >= kNumExpertsPerRank)) {
            asc_threadfence();
        }
#else
        asc_threadfence();
#endif
        asc_syncthreads();
        if (core_idx == 0 && thread_idx == 0) {
            *kWs.dispatch_epoch.get_ptr(buffer) = next_epoch;
            if constexpr (!kLowLatency) {
                asc_threadfence();
            }
        }
#if TL_S4_OPT_META_URMA
        if constexpr (kOptMetaUrma) {
            alignas(32) __ubuf__ uint16_t ub_expert_off[kConfig.num_experts];
            alignas(32) __ubuf__ uint32_t ub_peer_chunks[8];
            if (thread_idx == 0) {
                for (uint32_t dst_r = dst_rank_begin; dst_r < dst_rank_end; ++dst_r) {
                    uint32_t off_acc = 0u;
                    for (uint32_t le = 0u; le < kNumExpertsPerRank; ++le) {
                        const uint32_t eidx = dst_r * kNumExpertsPerRank + le;
                        ub_expert_off[eidx] = static_cast<uint16_t>(off_acc);
                        off_acc += ub_expert_send_count[eidx];
                    }
                    const uint32_t n_chunks = (off_acc <= kMetaChunk0Cap)
                        ? 1u
                        : (1u + simt_util::cdiv(off_acc - kMetaChunk0Cap, kMetaChunkNCap));
                    auto* pkt = kWs.meta_urma_send.get_ptr(buffer, static_cast<uint64_t>(dst_r) * kWs.meta_slot_bytes);
                    asc_stcg(reinterpret_cast<__gm__ uint32_t*>(pkt + 0u), off_acc);
                    asc_stcg(reinterpret_cast<__gm__ uint32_t*>(pkt + 4u), n_chunks);
                    for (uint32_t le = 0u; le < kMetaMaxLocalExperts; le += 2u) {
                        const uint32_t c0 = (le < kNumExpertsPerRank) ? ub_expert_send_count[dst_r * kNumExpertsPerRank + le] : 0u;
                        const uint32_t c1 = (le + 1u < kNumExpertsPerRank) ? ub_expert_send_count[dst_r * kNumExpertsPerRank + le + 1u] : 0u;
                        asc_stcg(reinterpret_cast<__gm__ uint32_t*>(pkt + 8u + (le >> 1) * 4u), (c0 & 0xFFFFu) | ((c1 & 0xFFFFu) << 16));
                        const uint32_t o0 = (le < kNumExpertsPerRank) ? static_cast<uint32_t>(ub_expert_off[dst_r * kNumExpertsPerRank + le]) : 0u;
                        const uint32_t o1 = (le + 1u < kNumExpertsPerRank) ? static_cast<uint32_t>(ub_expert_off[dst_r * kNumExpertsPerRank + le + 1u]) : 0u;
                        asc_stcg(reinterpret_cast<__gm__ uint32_t*>(pkt + 32u + (le >> 1) * 4u), (o0 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16));
                    }
                    asc_stcg(reinterpret_cast<__gm__ uint64_t*>(pkt + 56u), 0ull);
                    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                        asc_stcg(
                            reinterpret_cast<__gm__ uint64_t*>(
                                pkt + static_cast<uint64_t>(ch) * kMetaChunkBytes + (kMetaChunkBytes - sizeof(uint64_t))),
                            epoch_val);
                    }
                    ub_peer_chunks[dst_r - dst_rank_begin] = n_chunks;
                }
            }
            asc_syncthreads();
            const uint32_t num_hits = ub_hit_count[0];
            for (uint32_t h = thread_idx; h < num_hits; h += kNumDispatchThreads) {
                const uint64_t packed = ub_hit_pack[h];
                const uint32_t expert_idx = static_cast<uint32_t>(packed >> 48);
                const uint32_t slot_idx = static_cast<uint32_t>((packed >> 32) & 0xffffu);
                const uint32_t token_topk_idx = static_cast<uint32_t>(packed);
                const uint32_t dst_rank_idx = expert_idx / kNumExpertsPerRank;
                const uint32_t rec_idx = static_cast<uint32_t>(ub_expert_off[expert_idx]) + slot_idx;
                const uint32_t weight_bits =
                    kSGLangSharedExpert ? 0u : *kWs.input.topk_weights.get_ptr<uint32_t>(buffer, token_topk_idx);
                auto* pkt = kWs.meta_urma_send.get_ptr(buffer, static_cast<uint64_t>(dst_rank_idx) * kWs.meta_slot_bytes);
                asc_stcg(
                    reinterpret_cast<__gm__ uint64_t*>(pkt + meta_record_byte_offset_simt(rec_idx)),
                    (static_cast<uint64_t>(weight_bits) << 32) | static_cast<uint64_t>(token_topk_idx));
            }
            asc_threadfence();
            asc_syncthreads();
            if (thread_idx == 0) {
                for (uint32_t dst_r = dst_rank_begin; dst_r < dst_rank_end; ++dst_r) {
                    asc_stcg(
                        kWs.meta_pack_ready.get_ptr(buffer, dst_r),
                        (epoch_val << 16) | static_cast<uint64_t>(ub_peer_chunks[dst_r - dst_rank_begin]));
                }
            }
        } else
#endif
        {
            const auto send_counts = [&]() __aicore__ __simt_callee__ {
                for (uint32_t expert_idx = expert_begin + thread_idx; expert_idx < expert_end;
                     expert_idx += kNumDispatchThreads) {
                    const auto remote_base = sym_map(buffer, expert_idx / kNumExpertsPerRank, ub_offsets);
                    asc_stcg(
                        kWs.expert_recv_count.get_ptr(
                            remote_base,
                            meta_bank * kNumMaxExperts + kConfig.get_expert_recv_idx(rank_idx, expert_idx % kNumExpertsPerRank)),
                        kCountArrivalBit | ub_expert_send_count[expert_idx]);
                }
            };
            if constexpr (kLowLatency) {
                send_counts();
            }

#if TL_S4_OPT_META
            if (use_ub_hits) {
                const uint32_t num_hits = ub_hit_count[0];
                for (uint32_t h = thread_idx; h < num_hits; h += kNumDispatchThreads) {
                    const uint64_t packed = ub_hit_pack[h];
                    const uint32_t expert_idx = static_cast<uint32_t>(packed >> 48);
                    const uint32_t slot_idx = static_cast<uint32_t>((packed >> 32) & 0xffffu);
                    const uint32_t token_topk_idx = static_cast<uint32_t>(packed);
                    const uint32_t dst_rank_idx = expert_idx / kNumExpertsPerRank;
                    const uint32_t local_expert_idx = expert_idx % kNumExpertsPerRank;
                    const auto remote_base = sym_map(buffer, dst_rank_idx, ub_offsets);
                    const uint32_t weight_bits = kSGLangSharedExpert ? 0u : *kWs.input.topk_weights.get_ptr<uint32_t>(buffer, token_topk_idx);
                    const auto dst_meta_ptr = kWs.fast_src_metadata.get_ptr(
                        remote_base,
                        meta_bank * kWs.fast_bank_elems +
                            kConfig.get_src_metadata_idx(local_expert_idx, rank_idx, slot_idx, kConfig.fast_slots));
                    asc_stcg(
                        dst_meta_ptr,
                        (static_cast<uint64_t>(weight_bits) << 32) | kRecordArrivalBit | token_topk_idx);
                }
            } else
#endif
            {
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
                        const uint32_t weight_bits = kSGLangSharedExpert ? 0u : *kWs.input.topk_weights.get_ptr<uint32_t>(buffer, token_topk_idx);
                        const auto dst_meta_ptr = kLowLatency
                            ? kWs.fast_src_metadata.get_ptr(
                                  remote_base,
                                  meta_bank * kWs.fast_bank_elems +
                                      kConfig.get_src_metadata_idx(local_expert_idx, rank_idx, slot_idx, kConfig.fast_slots))
                            : kWs.src_token_metadata.get_ptr(
                                  remote_base,
                                  kConfig.get_src_metadata_idx(local_expert_idx, rank_idx, slot_idx, 0));
                        asc_stcg(
                            dst_meta_ptr,
                            (static_cast<uint64_t>(weight_bits) << 32) | (kLowLatency ? kRecordArrivalBit : 0u) | token_topk_idx);
                    }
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
#if TL_S4_OPT_META
        if constexpr (kOptStreamE0 || kOptMetaUrma) {
            if (use_ub_hits) {
                const uint32_t total_routes = num_tokens * kConfig.num_topk;
                const uint32_t dst_meta_begin = core_idx * total_routes / num_metadata_cores;
                const uint32_t dst_meta_end = (core_idx + 1u) * total_routes / num_metadata_cores;
                for (uint32_t token_topk_idx = dst_meta_begin + thread_idx; token_topk_idx < dst_meta_end;
                     token_topk_idx += kNumDispatchThreads) {
                    const auto expert_idx = *kWs.input.topk_idx.get_ptr<uint32_t>(buffer, token_topk_idx);
                    *kWs.token_dst_metadata.get_ptr(buffer, token_topk_idx) =
                        expert_idx == ~uint32_t{0} ? ~uint32_t{0}
                                                   : ((expert_idx / kNumExpertsPerRank) << 24) | 0x00ffffffu;
                }
            }
        }
#endif
    }

    if constexpr (kOptEarlyE0 || kOptW1Preload) {
        const uint32_t w1_slot = early_e0_wave1_slot_simt(core_idx, num_tokens);
        if (w1_slot < kLocalN1BlksPerDomain) {
            asc_threadfence();
            asc_syncthreads();
            return;
        }
    }

    uint32_t num_contributed_m_blocks = 0;
#if TL_S4_OPT_META
    alignas(32) __ubuf__ uint32_t ub_warp_carry[8];
    alignas(32) __ubuf__ uint32_t ub_warp_nz[8];
    const uint32_t agg_start = kOptEarlyE0
        ? (1u + early_e0_agg_idx_simt(core_idx, early_e0_wave1_slot_simt(core_idx, num_tokens)))
        : (kOptW1Preload
               ? early_e0_agg_idx_simt(core_idx, early_e0_wave1_slot_simt(core_idx, num_tokens))
               : (kOptStreamE0 ? (core_idx == 0u ? kNumAICores : core_idx) : core_idx));
    const uint32_t agg_step = (kOptEarlyE0 || kOptW1Preload) ? kNumNonE0Wave1Cores : kNumAICores;
    for (uint32_t local_expert_idx = agg_start; local_expert_idx < kNumExpertsPerRank; local_expert_idx += agg_step) {
        const auto src_m_end_ptr = kWs.expert_src_m_end.get_ptr(buffer, local_expert_idx * kConfig.src_m_end_gm_stride);
        uint32_t carry = 0, num_src_ranks = 0;
        constexpr uint32_t kPollWidth = 2u * kNumThreadsPerWarp;
        const uint32_t lane_idx = thread_idx & (kNumThreadsPerWarp - 1u);
        const uint32_t warp_id = thread_idx >> 5;
        for (uint32_t src_rank_begin = 0; src_rank_begin < kConfig.num_ranks; src_rank_begin += kPollWidth) {
            const uint32_t src_rank_idx = src_rank_begin + thread_idx;
            uint32_t prefix = 0;
            if (thread_idx < kPollWidth) {
                if (src_rank_idx < kConfig.num_ranks) {
#if TL_S4_OPT_META_URMA
                    if constexpr (kOptMetaUrma) {
                        auto* slot_ptr = kWs.meta_urma_recv.get_ptr(
                            buffer, (meta_bank * kConfig.num_ranks + src_rank_idx) * kWs.meta_slot_bytes);
                        auto* tail0_ptr = reinterpret_cast<__gm__ uint64_t*>(
                            slot_ptr + (kMetaChunkBytes - sizeof(uint64_t)));
                        uint64_t tail0_val = 0ull;
                        TL_S4_SIMT_WAIT_UNTIL(
                            (tail0_val = asc_ldcg(tail0_ptr)) == epoch_val,
                            __asc_simt_vf::printf("TL MegaMoE S4 meta URMA timeout: core=%u expert=%u src=%u tail0=0x%llx ep=0x%llx\n",
                                                  core_idx, local_expert_idx, src_rank_idx,
                                                  static_cast<unsigned long long>(tail0_val),
                                                  static_cast<unsigned long long>(epoch_val)));
                        const uint32_t n_chunks = asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(slot_ptr + 4u));
                        for (uint32_t ch = 1u; ch < n_chunks; ++ch) {
                            auto* tailc_ptr = reinterpret_cast<__gm__ uint64_t*>(
                                slot_ptr + static_cast<uint64_t>(ch) * kMetaChunkBytes + (kMetaChunkBytes - sizeof(uint64_t)));
                            TL_S4_SIMT_WAIT_UNTIL(
                                asc_ldcg(tailc_ptr) == epoch_val,
                                __asc_simt_vf::printf("TL MegaMoE S4 meta URMA chunk timeout: core=%u src=%u ch=%u\n",
                                                      core_idx, src_rank_idx, ch));
                        }
                        const uint32_t cnt_word = asc_ldcg(
                            reinterpret_cast<__gm__ uint32_t*>(slot_ptr + 8u + (local_expert_idx >> 1) * 4u));
                        prefix = (cnt_word >> ((local_expert_idx & 1u) * 16u)) & 0xFFFFu;
                        *kWs.expert_recv_stats.get_ptr(buffer, src_rank_idx * kNumExpertsPerRank + local_expert_idx) = prefix;
                    } else
#endif
                    {
                        const auto recv_count_ptr = reinterpret_cast<__gm__ volatile uint32_t*>(
                            kWs.expert_recv_count.get_ptr(
                                buffer, meta_bank * kNumMaxExperts + kConfig.get_expert_recv_idx(src_rank_idx, local_expert_idx)));
                        TL_S4_SIMT_WAIT_UNTIL(
                            (prefix = *recv_count_ptr) != 0,
                            __asc_simt_vf::printf("TL MegaMoE S4 source count timeout: core=%u expert=%u src=%u\n",
                                                  core_idx, local_expert_idx, src_rank_idx));
                        *recv_count_ptr = 0;
                        prefix &= kCountValueMask;
                        *kWs.expert_recv_stats.get_ptr(buffer, src_rank_idx * kNumExpertsPerRank + local_expert_idx) = prefix;
                    }
                }
                const uint32_t warp_nz = asc_reduce_add(static_cast<uint32_t>(prefix != 0));
                #pragma unroll
                for (uint32_t lane_offset = 1; lane_offset < kNumThreadsPerWarp; lane_offset *= 2) {
                    const uint32_t prev = asc_shfl_up(prefix, lane_offset);
                    if (lane_idx >= lane_offset) {
                        prefix += prev;
                    }
                }
                if (lane_idx == kNumThreadsPerWarp - 1u) {
                    ub_warp_carry[warp_id] = prefix;
                    ub_warp_nz[warp_id] = warp_nz;
                }
            }
            asc_syncthreads();
            if (thread_idx < kPollWidth && src_rank_idx < kConfig.num_ranks) {
                const uint32_t w_off = (warp_id != 0u) ? ub_warp_carry[0] : 0u;
                src_m_end_ptr[src_rank_idx] = carry + w_off + prefix;
            }
            carry += ub_warp_carry[0] + ub_warp_carry[1];
            num_src_ranks += ub_warp_nz[0] + ub_warp_nz[1];
            asc_syncthreads();
        }
        if (thread_idx == 0) {
            *kWs.expert_src_m_stride.get_ptr(buffer, local_expert_idx) = get_src_m_stride(carry, num_src_ranks);
            if (cumulative_local_expert_recv_stats != nullptr) {
                asc_atomic_add(cumulative_local_expert_recv_stats + local_expert_idx, static_cast<int32_t>(carry));
            }
            num_contributed_m_blocks += kConfig.get_routed_m_blocks(carry);
        }
        if constexpr (kOptEarlyE0 || kOptW1Preload) {
            if (thread_idx < 2u * kNumThreadsPerWarp) {
                asc_threadfence();
            }
            asc_syncthreads();
            if (thread_idx == 0) {
                asc_stcg(kWs.progress.metadata_ready.get_ptr(buffer, local_expert_idx % kNumAICores), kMetadataPrefixesReady);
            }
        }
    }
#else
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
                    kWs.expert_recv_count.get_ptr(
                        buffer, meta_bank * kNumMaxExperts + kConfig.get_expert_recv_idx(src_rank_idx, local_expert_idx)));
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
#endif
#if TL_S4_OPT_META
    if constexpr (kOptEarlyE0 || kOptW1Preload) {
        if (agg_start < kNumExpertsPerRank && thread_idx == 0) {
            asc_atomic_add(kWs.routed_m_block_count.get_ptr(buffer), kCountArrivalBit + num_contributed_m_blocks);
        }
    } else if (agg_start < kNumExpertsPerRank) {
        if (thread_idx < 2u * kNumThreadsPerWarp) {
            asc_threadfence();
        }
        asc_syncthreads();
        if (thread_idx == 0) {
            asc_stcg(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), kMetadataPrefixesReady);
            asc_atomic_add(kWs.routed_m_block_count.get_ptr(buffer), kCountArrivalBit + num_contributed_m_blocks);
        }
    }
#else
    if (thread_idx < kNumThreadsPerWarp && core_idx < kNumExpertsPerRank) {
        asc_threadfence();
        if (thread_idx == 0) {
            asc_stcg(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), kMetadataPrefixesReady);
            asc_atomic_add(kWs.routed_m_block_count.get_ptr(buffer), kCountArrivalBit + num_contributed_m_blocks);
        }
    }
#endif
    if (thread_idx == 0) {
        const bool skip_final_wait =
            kLowLatency && (kOptCoopDispAiv0 > 0u) && !kOptEarlyE0 && !kOptW1Preload &&
            (core_idx >= kNumAICores - kOptCoopDispAiv0);
        if (!skip_final_wait) {
            const auto routed_m_block_count_ptr =
                reinterpret_cast<__gm__ volatile uint32_t*>(kWs.routed_m_block_count.get_ptr(buffer));
            constexpr uint32_t kExpectedMetaArrivals = kOptEarlyE0
                ? (1u + s4_min(kNumExpertsPerRank - 1u, kNumNonE0Wave1Cores))
                : (kOptW1Preload ? s4_min(kNumExpertsPerRank, kNumNonE0Wave1Cores)
                                 : s4_min(kNumExpertsPerRank, kNumAICores));
            uint32_t packed_count;
            TL_S4_SIMT_WAIT_UNTIL(
                ((packed_count = *routed_m_block_count_ptr) & ~kCountValueMask) ==
                    kExpectedMetaArrivals * kCountArrivalBit,
                __asc_simt_vf::printf("TL MegaMoE S4 metadata count timeout: rank=%u core=%u packed=0x%x\n",
                                      rank_idx, core_idx, packed_count));
            if constexpr (kOptEarlyE0) {
                const uint32_t agg_idx = early_e0_agg_idx_simt(core_idx, early_e0_wave1_slot_simt(core_idx, num_tokens));
                if (agg_idx == 0u && cumulative_local_expert_recv_stats != nullptr) {
                    const uint32_t total_e0 =
                        asc_ldcg(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u)) & kCountValueMask;
                    asc_atomic_add(cumulative_local_expert_recv_stats, static_cast<int32_t>(total_e0));
                }
                for (uint32_t c = agg_idx; c < kNumAICores; c += kNumNonE0Wave1Cores) {
                    asc_stcg(kWs.progress.metadata_ready.get_ptr(buffer, c), kMetadataComplete);
                }
            } else if constexpr (kOptStreamE0) {
                if (core_idx == 0u && cumulative_local_expert_recv_stats != nullptr) {
                    const uint32_t total_e0 =
                        asc_ldcg(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u)) & kCountValueMask;
                    asc_atomic_add(cumulative_local_expert_recv_stats, static_cast<int32_t>(total_e0));
                }
            }
        }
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
        if constexpr (kOptStreamE0) {
            if (local_expert_idx == 0u) {
                const uint32_t m_begin = expert_m_block_idx * BLOCK_M;
                if (expert_m_begin != nullptr) {
                    *expert_m_begin = m_begin;
                }
                return s4_min(BLOCK_M, num_expert_tokens - m_begin);
            }
        }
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
        } else if (!kSkipShared && (kEarlySharedL2 || metadata_ready) && shared_l2_base < num_shared_l2_tasks &&
                   (!kLowLatency || kEarlySharedL2 || (l1_base >= num_l1_tasks && l2_base >= num_l2_tasks))) {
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

        const uint32_t phase_idx = static_cast<uint32_t>(phase) - 1;
        const uint32_t phase_offsets[4]{
            kEarlySharedL2 ? (num_shared_l1_tasks + num_shared_l2_tasks) : num_shared_l1_tasks,
            kEarlySharedL2 ? (num_shared_l1_tasks + num_shared_l2_tasks + num_l1_tasks) : (num_shared_l1_tasks + num_l1_tasks),
            0,
            kEarlySharedL2 ? num_shared_l1_tasks : (num_shared_l1_tasks + num_l1_tasks + num_l2_tasks)};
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

template <bool kAllRoutesValid>
__simd_callee__ inline void accumulate_sglang_route(
    __ubuf__ bfloat16_t*& input,
    uint32_t row,
    uint32_t num_routed,
    uint32_t num_channels,
    float weight,
    const vector_bfloat16_t& zero_bf16,
    vector_float& sum0,
    vector_float& sum1) {
    if constexpr (!kAllRoutesValid) {
        if (row >= num_routed) {
            return;
        }
    }
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t value;
    vector_float value0, value1;
    asc_loadalign_postupdate(value, input, num_channels);
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0),
              reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
    asc_mul_scalar(value0, value0, weight, mask_b32);
    asc_mul_scalar(value1, value1, weight, mask_b32);
    asc_add(sum0, sum0, value0, mask_b32);
    asc_add(sum1, sum1, value1, mask_b32);
}

template <bool kAllRoutesValid, typename... RouteWeights>
__simd_vf__ inline void vf_combine_reduce_sglang(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ bfloat16_t* output,
    uint32_t num_routed,
    uint32_t num_channels,
    RouteWeights... route_weights) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto output_ptr = output;
    for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
        auto input_ptr = inputs + channel_idx;
        uint32_t row = 0;
        (accumulate_sglang_route<kAllRoutesValid>(
             input_ptr, row++, num_routed, num_channels, route_weights, zero_bf16, sum0, sum1),
         ...);
        // SGLang rounds routed sum to BF16 before scaling and adding shared output.
        vector_bfloat16_t rounded0, rounded1;
        asc_float2bfloat16_rn(rounded0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(rounded1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_bfloat162float(sum0, rounded0, mask_b16, ASC_POSITION_EVEN);
        asc_bfloat162float(sum1, rounded1, mask_b16, ASC_POSITION_EVEN);
        asc_mul_scalar(sum0, sum0, kSGLangRoutedScale, mask_b32);
        asc_mul_scalar(sum1, sum1, kSGLangRoutedScale, mask_b32);

        vector_bfloat16_t sh_val;
        vector_float sh0, sh1;
        asc_loadalign(sh_val, input_ptr);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sh0),
                  reinterpret_cast<vector_bfloat16_t&>(sh1), zero_bf16, sh_val);
        asc_add(sum0, sum0, sh0, mask_b32);
        asc_add(sum1, sum1, sh1, mask_b32);

        vector_bfloat16_t output0, output1;
        asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output0), mask_b32);
        output_ptr += kNumChannelsPerVector / 2;
        asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output1), mask_b32);
        output_ptr += kNumChannelsPerVector / 2;
    }
}

template <size_t... Is>
struct s4_index_sequence {};

template <size_t N, size_t... Is>
struct s4_make_index_sequence_impl : s4_make_index_sequence_impl<N - 1, N - 1, Is...> {};

template <size_t... Is>
struct s4_make_index_sequence_impl<0, Is...> {
    using type = s4_index_sequence<Is...>;
};

template <size_t N>
using s4_make_index_sequence = typename s4_make_index_sequence_impl<N>::type;

template <typename Reduce, size_t... Slots>
__aicore__ __forceinline__ void with_sglang_route_weights(
    __gm__ float* route_weights,
    uint32_t valid_routes,
    s4_index_sequence<Slots...>,
    Reduce reduce) {
    constexpr uint32_t kAllRouted = static_cast<uint32_t>((uint64_t{1} << sizeof...(Slots)) - 1);
    const auto bits = reinterpret_cast<__gm__ uint32_t*>(route_weights);
    const uint32_t routed_mask = valid_routes & kAllRouted;
    if (routed_mask == kAllRouted) {
        reduce.template operator()<true>(__builtin_bit_cast(float, asc_load_dev(bits + Slots))...);
    } else {
        float packed_weights[sizeof...(Slots)]{};
        uint32_t row = 0;
        for (uint64_t remaining = routed_mask; remaining != 0; remaining &= remaining - 1) {
            const uint32_t slot = static_cast<uint32_t>(asc_ffz(~remaining));
            packed_weights[row++] = __builtin_bit_cast(float, asc_load_dev(bits + slot));
        }
        reduce.template operator()<false>(packed_weights[Slots]...);
    }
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

    uint32_t channel_idx = 0;
    if constexpr (kLowLatency) {
        for (; channel_idx + 2 * kNumChannelsPerVector <= num_channels; channel_idx += 2 * kNumChannelsPerVector) {
            vector_float sum0a, sum1a, sum0b, sum1b;
            asc_duplicate_scalar(sum0a, 0.0f);
            asc_duplicate_scalar(sum1a, 0.0f);
            asc_duplicate_scalar(sum0b, 0.0f);
            asc_duplicate_scalar(sum1b, 0.0f);
            auto input_ptr_a = inputs + channel_idx;
            auto input_ptr_b = inputs + channel_idx + kNumChannelsPerVector;
            for (uint32_t input_idx = 0; input_idx < num_inputs; ++input_idx) {
                vector_bfloat16_t va, vb;
                vector_float va0, va1, vb0, vb1;
                asc_loadalign_postupdate(va, input_ptr_a, num_channels);
                asc_loadalign_postupdate(vb, input_ptr_b, num_channels);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(va0),
                          reinterpret_cast<vector_bfloat16_t&>(va1), zero_bf16, va);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(vb0),
                          reinterpret_cast<vector_bfloat16_t&>(vb1), zero_bf16, vb);
                asc_add(sum0a, sum0a, va0, mask_b32);
                asc_add(sum1a, sum1a, va1, mask_b32);
                asc_add(sum0b, sum0b, vb0, mask_b32);
                asc_add(sum1b, sum1b, vb1, mask_b32);
            }
            vector_bfloat16_t o0a, o1a, o0b, o1b;
            asc_float2bfloat16_rn(o0a, sum0a, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(o0a), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            asc_float2bfloat16_rn(o1a, sum1a, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(o1a), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            asc_float2bfloat16_rn(o0b, sum0b, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(o0b), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            asc_float2bfloat16_rn(o1b, sum1b, mask_b32, ASC_POSITION_EVEN);
            asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(o1b), mask_b32);
            output_ptr += kNumChannelsPerVector / 2;
            if constexpr (kRMSNorm) {
                asc_bfloat162float(sum0a, o0a, mask_b16, ASC_POSITION_EVEN);
                asc_bfloat162float(sum1a, o1a, mask_b16, ASC_POSITION_EVEN);
                asc_bfloat162float(sum0b, o0b, mask_b16, ASC_POSITION_EVEN);
                asc_bfloat162float(sum1b, o1b, mask_b16, ASC_POSITION_EVEN);
                asc_mul(sum0a, sum0a, sum0a, mask_b32);
                asc_mul(sum1a, sum1a, sum1a, mask_b32);
                asc_mul(sum0b, sum0b, sum0b, mask_b32);
                asc_mul(sum1b, sum1b, sum1b, mask_b32);
                asc_add(square_sum, square_sum, sum0a, mask_b32);
                asc_add(square_sum, square_sum, sum1a, mask_b32);
                asc_add(square_sum, square_sum, sum0b, mask_b32);
                asc_add(square_sum, square_sum, sum1b, mask_b32);
            }
        }
    }
    for (; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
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
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_float inv_rms, one;
    asc_loadalign(inv_rms, row_square_sum);
    asc_reduce_sum(inv_rms, inv_rms, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / kHidden, mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    for (uint32_t channel_idx = 0; channel_idx < kHidden; channel_idx += kNumChannelsPerVector) {
        vector_bfloat16_t row_bf16, weight_bf16;
        vector_float v0, v1, w0, w1;
        asc_loadalign(row_bf16, row + channel_idx);
        asc_loadalign(weight_bf16, weight + channel_idx);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0),
                  reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, row_bf16);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(w0),
                  reinterpret_cast<vector_bfloat16_t&>(w1), zero_bf16, weight_bf16);
        asc_mul(v0, v0, inv_rms, mask_b32);
        asc_mul(v1, v1, inv_rms, mask_b32);
        asc_mul(v0, v0, w0, mask_b32);
        asc_mul(v1, v1, w1, mask_b32);
        vector_bfloat16_t p0, p1;
        asc_float2bfloat16_rn(p0, v0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + channel_idx), reinterpret_cast<vector_float&>(p0), mask_b32);
        asc_float2bfloat16_rn(p1, v1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(row + channel_idx + kNumChannelsPerVector / 2),
                            reinterpret_cast<vector_float&>(p1), mask_b32);
    }
}

template <uint32_t kNumBytes>
__simd_vf__ inline void vf_fill_sentinel(__ubuf__ uint32_t* dst) {
    static_assert(kNumBytes % sizeof(vector_uint32_t) == 0);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t value;
    asc_duplicate_scalar(value, kCombineSentinelU32);
    auto ptr = dst;
    for (uint32_t offset = 0; offset < kNumBytes; offset += sizeof(vector_uint32_t)) {
        asc_storealign_postupdate(ptr, value, sizeof(vector_uint32_t) / sizeof(uint32_t), mask);
    }
}

__simd_vf__ inline void vf_check_sentinel(
    __ubuf__ bfloat16_t* row, uint32_t num_channels, __ubuf__ uint16_t* status, uint32_t status_idx) {
    constexpr uint32_t kVec = sizeof(vector_uint16_t) / sizeof(uint16_t);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    auto ptr = reinterpret_cast<__ubuf__ uint16_t*>(row);
    vector_uint16_t acc0, acc1, acc2, acc3;
    asc_loadalign_postupdate(acc0, ptr, kVec);
    uint32_t ch = kVec;
    if (num_channels >= 4 * kVec) {
        asc_loadalign_postupdate(acc1, ptr, kVec);
        asc_loadalign_postupdate(acc2, ptr, kVec);
        asc_loadalign_postupdate(acc3, ptr, kVec);
        ch = 4 * kVec;
        for (; ch + 3 * kVec < num_channels; ch += 4 * kVec) {
            vector_uint16_t v0, v1, v2, v3;
            asc_loadalign_postupdate(v0, ptr, kVec);
            asc_loadalign_postupdate(v1, ptr, kVec);
            asc_loadalign_postupdate(v2, ptr, kVec);
            asc_loadalign_postupdate(v3, ptr, kVec);
            asc_max(acc0, acc0, v0, mask);
            asc_max(acc1, acc1, v1, mask);
            asc_max(acc2, acc2, v2, mask);
            asc_max(acc3, acc3, v3, mask);
        }
        asc_max(acc0, acc0, acc1, mask);
        asc_max(acc2, acc2, acc3, mask);
        asc_max(acc0, acc0, acc2, mask);
    }
    for (; ch < num_channels; ch += kVec) {
        vector_uint16_t v0;
        asc_loadalign_postupdate(v0, ptr, kVec);
        asc_max(acc0, acc0, v0, mask);
    }
    asc_reduce_max(acc0, acc0, mask);
    asc_storealign_1st(status, acc0, static_cast<int32_t>(status_idx));
}

template <uint32_t kHidden>
__simd_vf__ inline void vf_unpack_bf16_to_f32(__ubuf__ bfloat16_t* src, __ubuf__ float* dst) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto src_ptr = src;
    auto dst_ptr = dst;
    for (uint32_t ch = 0; ch < kHidden; ch += kNumChannelsPerVector) {
        vector_bfloat16_t v;
        vector_float f0, f1;
        asc_loadalign_postupdate(v, src_ptr, kNumChannelsPerVector);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                  reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, v);
        asc_storealign_postupdate(dst_ptr, f0, kNumChannelsPerVector / 2, mask_b32);
        asc_storealign_postupdate(dst_ptr, f1, kNumChannelsPerVector / 2, mask_b32);
    }
}

template <bool kHasShared, bool kCheckSentinel>
__simd_callee__ inline void combine_reduce_rms_sentinel_f32_vec(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ float*& sum_f32_ptr,
    uint32_t channel_idx,
    uint32_t num_routed,
    uint32_t num_channels,
    const vector_bfloat16_t& zero_bf16,
    vector_uint16_t& smax0,
    vector_uint16_t& smax1,
    vector_float& square_sum) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float sum0, sum1;
    auto input_ptr = inputs + channel_idx;
    if (num_routed > 0) {
        vector_bfloat16_t first;
        asc_loadalign_postupdate(first, input_ptr, num_channels);
        if constexpr (kCheckSentinel) {
            asc_max(smax0, smax0, reinterpret_cast<vector_uint16_t&>(first), mask_b16);
        }
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0),
                  reinterpret_cast<vector_bfloat16_t&>(sum1), zero_bf16, first);
        uint32_t r = 1;
        for (; r + 1 < num_routed; r += 2) {
            vector_bfloat16_t va, vb;
            vector_float f0, f1, g0, g1;
            asc_loadalign_postupdate(va, input_ptr, num_channels);
            asc_loadalign_postupdate(vb, input_ptr, num_channels);
            if constexpr (kCheckSentinel) {
                asc_max(smax1, smax1, reinterpret_cast<vector_uint16_t&>(va), mask_b16);
                asc_max(smax0, smax0, reinterpret_cast<vector_uint16_t&>(vb), mask_b16);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, va);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(g0),
                      reinterpret_cast<vector_bfloat16_t&>(g1), zero_bf16, vb);
            asc_add(sum0, sum0, f0, mask_b32);
            asc_add(sum1, sum1, f1, mask_b32);
            asc_add(sum0, sum0, g0, mask_b32);
            asc_add(sum1, sum1, g1, mask_b32);
        }
        if (r < num_routed) {
            vector_bfloat16_t v;
            vector_float v0, v1;
            asc_loadalign_postupdate(v, input_ptr, num_channels);
            if constexpr (kCheckSentinel) {
                asc_max(smax1, smax1, reinterpret_cast<vector_uint16_t&>(v), mask_b16);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0),
                      reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, v);
            asc_add(sum0, sum0, v0, mask_b32);
            asc_add(sum1, sum1, v1, mask_b32);
        }
    } else {
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
    }
    if constexpr (kHasShared) {
        vector_bfloat16_t sh;
        vector_float sh0, sh1;
        asc_loadalign(sh, input_ptr);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sh0),
                  reinterpret_cast<vector_bfloat16_t&>(sh1), zero_bf16, sh);
        asc_add(sum0, sum0, sh0, mask_b32);
        asc_add(sum1, sum1, sh1, mask_b32);
    }
    // Preserve exact BF16-rounded sum semantics, store directly as FP32 to avoid re-unpack in vf_rms_norm_f32
    vector_bfloat16_t output0, output1;
    asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
    asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
    asc_bfloat162float(sum0, output0, mask_b16, ASC_POSITION_EVEN);
    asc_bfloat162float(sum1, output1, mask_b16, ASC_POSITION_EVEN);
    asc_storealign_postupdate(sum_f32_ptr, sum0, kNumChannelsPerVector / 2, mask_b32);
    asc_storealign_postupdate(sum_f32_ptr, sum1, kNumChannelsPerVector / 2, mask_b32);
    asc_mul(sum0, sum0, sum0, mask_b32);
    asc_add(square_sum, square_sum, sum0, mask_b32);
    asc_mul(sum1, sum1, sum1, mask_b32);
    asc_add(square_sum, square_sum, sum1, mask_b32);
}

template <bool kHasShared, bool kCheck512BOnly, bool kIsSecondHalf = false, bool kCheckSentinel = true>
__simd_vf__ inline void vf_combine_reduce_rms_sentinel_f32_half(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ float* sum_f32,
    uint32_t num_routed,
    uint32_t num_channels,
    __ubuf__ float* row_square_sum,
    __ubuf__ uint16_t* status,
    uint32_t status_idx) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_uint16_t smax0, smax1;
    if constexpr (kCheckSentinel) {
        asc_duplicate_scalar(smax0, uint16_t{0});
        asc_duplicate_scalar(smax1, uint16_t{0});
    }
    vector_float square_sum;
    if constexpr (kIsSecondHalf) {
        asc_loadalign(square_sum, row_square_sum);
    } else {
        asc_duplicate_scalar(square_sum, 0.0f);
    }
    auto sum_f32_ptr = sum_f32;
    if constexpr (kCheckSentinel && kCheck512BOnly) {
        for (uint32_t ch = 0; ch < num_channels; ch += 2 * kNumChannelsPerVector) {
            combine_reduce_rms_sentinel_f32_vec<kHasShared, false>(
                inputs, sum_f32_ptr, ch, num_routed, num_channels, zero_bf16, smax0, smax1, square_sum);
            combine_reduce_rms_sentinel_f32_vec<kHasShared, true>(
                inputs, sum_f32_ptr, ch + kNumChannelsPerVector, num_routed, num_channels, zero_bf16, smax0, smax1, square_sum);
        }
    } else {
        for (uint32_t ch = 0; ch < num_channels; ch += kNumChannelsPerVector) {
            combine_reduce_rms_sentinel_f32_vec<kHasShared, kCheckSentinel>(
                inputs, sum_f32_ptr, ch, num_routed, num_channels, zero_bf16, smax0, smax1, square_sum);
        }
    }
    asc_storealign(row_square_sum, square_sum, mask_b32);
    if constexpr (kCheckSentinel) {
        asc_max(smax0, smax0, smax1, mask_b16);
        asc_reduce_max(smax0, smax0, mask_b16);
        asc_storealign_1st(status, smax0, static_cast<int32_t>(status_idx));
    }
}

template <bool kHasShared, bool kCheck512BOnly, bool kCheckSentinel = true>
__simd_vf__ inline void vf_combine_reduce_rms_sentinel_f32(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ float* sum_f32,
    uint32_t num_routed,
    uint32_t num_channels,
    __ubuf__ float* row_square_sum,
    __ubuf__ uint16_t* status) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_uint16_t smax0, smax1;
    if constexpr (kCheckSentinel) {
        asc_duplicate_scalar(smax0, uint16_t{0});
        asc_duplicate_scalar(smax1, uint16_t{0});
    }
    vector_float square_sum;
    asc_duplicate_scalar(square_sum, 0.0f);
    auto sum_f32_ptr = sum_f32;
    if constexpr (kCheckSentinel && kCheck512BOnly) {
        for (uint32_t ch = 0; ch < num_channels; ch += 2 * kNumChannelsPerVector) {
            combine_reduce_rms_sentinel_f32_vec<kHasShared, false>(
                inputs, sum_f32_ptr, ch, num_routed, num_channels, zero_bf16, smax0, smax1, square_sum);
            combine_reduce_rms_sentinel_f32_vec<kHasShared, true>(
                inputs, sum_f32_ptr, ch + kNumChannelsPerVector, num_routed, num_channels, zero_bf16, smax0, smax1, square_sum);
        }
    } else {
        for (uint32_t ch = 0; ch < num_channels; ch += kNumChannelsPerVector) {
            combine_reduce_rms_sentinel_f32_vec<kHasShared, kCheckSentinel>(
                inputs, sum_f32_ptr, ch, num_routed, num_channels, zero_bf16, smax0, smax1, square_sum);
        }
    }
    asc_storealign(row_square_sum, square_sum, mask_b32);
    if constexpr (kCheckSentinel) {
        asc_max(smax0, smax0, smax1, mask_b16);
        asc_reduce_max(smax0, smax0, mask_b16);
        asc_storealign_1st(status, smax0, 0);
    }
}

template <uint32_t kHidden>
__simd_vf__ inline void vf_rms_norm_f32(
    __ubuf__ float* sum_f32,
    __ubuf__ float* weight_f32,
    __ubuf__ bfloat16_t* out_bf16,
    float rms_eps,
    __ubuf__ float* row_square_sum) {
    constexpr uint32_t kVecF32 = sizeof(vector_float) / sizeof(float);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float inv_rms, one;
    asc_loadalign(inv_rms, row_square_sum);
    asc_reduce_sum(inv_rms, inv_rms, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / kHidden, mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    auto s_ptr = sum_f32;
    auto w_ptr = weight_f32;
    auto o_ptr = out_bf16;
    for (uint32_t ch = 0; ch < kHidden; ch += 2 * kVecF32) {
        vector_float v0, v1, w0, w1;
        vector_bfloat16_t p0, p1;
        asc_loadalign_postupdate(v0, s_ptr, kVecF32);
        asc_loadalign_postupdate(v1, s_ptr, kVecF32);
        asc_loadalign_postupdate(w0, w_ptr, kVecF32);
        asc_loadalign_postupdate(w1, w_ptr, kVecF32);
        asc_mul(v0, v0, inv_rms, mask_b32);
        asc_mul(v1, v1, inv_rms, mask_b32);
        asc_mul(v0, v0, w0, mask_b32);
        asc_mul(v1, v1, w1, mask_b32);
        asc_float2bfloat16_rn(p0, v0, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(p1, v1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p0), mask_b32);
        o_ptr += kVecF32;
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p1), mask_b32);
        o_ptr += kVecF32;
    }
}

#if TL_S4_OPT_AIV0_PREREDUCE
template <bool kCheckSentinel>
__simd_callee__ inline void combine_reduce_routed_only_sentinel_f32_vec(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ float*& sum_f32_ptr,
    uint32_t channel_idx,
    uint32_t num_routed,
    uint32_t num_channels,
    const vector_bfloat16_t& zero_bf16,
    vector_uint16_t& smax0,
    vector_uint16_t& smax1) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float sum0, sum1;
    auto input_ptr = inputs + channel_idx;
    if (num_routed > 0) {
        vector_bfloat16_t first;
        asc_loadalign_postupdate(first, input_ptr, num_channels);
        if constexpr (kCheckSentinel) {
            asc_max(smax0, smax0, reinterpret_cast<vector_uint16_t&>(first), mask_b16);
        }
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0),
                  reinterpret_cast<vector_bfloat16_t&>(sum1), zero_bf16, first);
        uint32_t r = 1;
        for (; r + 1 < num_routed; r += 2) {
            vector_bfloat16_t va, vb;
            vector_float f0, f1, g0, g1;
            asc_loadalign_postupdate(va, input_ptr, num_channels);
            asc_loadalign_postupdate(vb, input_ptr, num_channels);
            if constexpr (kCheckSentinel) {
                asc_max(smax1, smax1, reinterpret_cast<vector_uint16_t&>(va), mask_b16);
                asc_max(smax0, smax0, reinterpret_cast<vector_uint16_t&>(vb), mask_b16);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, va);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(g0),
                      reinterpret_cast<vector_bfloat16_t&>(g1), zero_bf16, vb);
            asc_add(sum0, sum0, f0, mask_b32);
            asc_add(sum1, sum1, f1, mask_b32);
            asc_add(sum0, sum0, g0, mask_b32);
            asc_add(sum1, sum1, g1, mask_b32);
        }
        if (r < num_routed) {
            vector_bfloat16_t v;
            vector_float v0, v1;
            asc_loadalign_postupdate(v, input_ptr, num_channels);
            if constexpr (kCheckSentinel) {
                asc_max(smax1, smax1, reinterpret_cast<vector_uint16_t&>(v), mask_b16);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0),
                      reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, v);
            asc_add(sum0, sum0, v0, mask_b32);
            asc_add(sum1, sum1, v1, mask_b32);
        }
    } else {
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
    }
    asc_storealign_postupdate(sum_f32_ptr, sum0, kNumChannelsPerVector / 2, mask_b32);
    asc_storealign_postupdate(sum_f32_ptr, sum1, kNumChannelsPerVector / 2, mask_b32);
}

template <bool kCheck512BOnly>
__simd_vf__ inline void vf_combine_reduce_routed_only_sentinel_f32_half(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ float* sum_f32,
    uint32_t num_routed,
    uint32_t num_channels,
    __ubuf__ uint16_t* status,
    uint32_t status_idx) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_uint16_t smax0, smax1;
    asc_duplicate_scalar(smax0, uint16_t{0});
    asc_duplicate_scalar(smax1, uint16_t{0});
    auto sum_ptr = sum_f32;
    if constexpr (kCheck512BOnly) {
        for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += 2 * kNumChannelsPerVector) {
            combine_reduce_routed_only_sentinel_f32_vec<false>(
                inputs, sum_ptr, channel_idx, num_routed, num_channels, zero_bf16, smax0, smax1);
            combine_reduce_routed_only_sentinel_f32_vec<true>(
                inputs, sum_ptr, channel_idx + kNumChannelsPerVector, num_routed, num_channels, zero_bf16, smax0, smax1);
        }
    } else {
        for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
            combine_reduce_routed_only_sentinel_f32_vec<true>(
                inputs, sum_ptr, channel_idx, num_routed, num_channels, zero_bf16, smax0, smax1);
        }
    }
    asc_max(smax0, smax0, smax1, mask_b16);
    asc_reduce_max(smax0, smax0, mask_b16);
    asc_storealign_1st(status, smax0, static_cast<int32_t>(status_idx));
}

template <uint32_t kHidden>
__simd_vf__ inline void vf_finalize_shared_and_rms_norm_f32(
    __ubuf__ float* sum_f32,
    __ubuf__ bfloat16_t* shared_bf16,
    __ubuf__ float* weight_f32,
    __ubuf__ bfloat16_t* out_bf16,
    float rms_eps,
    __ubuf__ float* row_square_sum) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kVecF32 = sizeof(vector_float) / sizeof(float);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_float square_sum;
    asc_duplicate_scalar(square_sum, 0.0f);
    auto sh_ptr = shared_bf16;
    auto s_rd = sum_f32;
    auto s_wr = sum_f32;
    for (uint32_t ch = 0; ch < kHidden; ch += kNumChannelsPerVector) {
        vector_bfloat16_t sh, o0, o1;
        vector_float sum0, sum1, sh0, sh1;
        asc_loadalign_postupdate(sum0, s_rd, kVecF32);
        asc_loadalign_postupdate(sum1, s_rd, kVecF32);
        asc_loadalign_postupdate(sh, sh_ptr, kNumChannelsPerVector);
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sh0),
                  reinterpret_cast<vector_bfloat16_t&>(sh1), zero_bf16, sh);
        asc_add(sum0, sum0, sh0, mask_b32);
        asc_add(sum1, sum1, sh1, mask_b32);
        asc_float2bfloat16_rn(o0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(o1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_bfloat162float(sum0, o0, mask_b16, ASC_POSITION_EVEN);
        asc_bfloat162float(sum1, o1, mask_b16, ASC_POSITION_EVEN);
        asc_storealign_postupdate(s_wr, sum0, kVecF32, mask_b32);
        asc_storealign_postupdate(s_wr, sum1, kVecF32, mask_b32);
        asc_mul(sum0, sum0, sum0, mask_b32);
        asc_add(square_sum, square_sum, sum0, mask_b32);
        asc_mul(sum1, sum1, sum1, mask_b32);
        asc_add(square_sum, square_sum, sum1, mask_b32);
    }
    asc_storealign(row_square_sum, square_sum, mask_b32);
    vector_float inv_rms, one;
    asc_reduce_sum(inv_rms, square_sum, mask_b32);
    asc_duplicate(inv_rms, inv_rms, mask_b32);
    asc_duplicate_scalar(one, 1.0f, mask_b32);
    asc_mul_scalar(inv_rms, inv_rms, 1.0f / kHidden, mask_b32);
    asc_add_scalar(inv_rms, inv_rms, rms_eps, mask_b32);
    asc_sqrt(inv_rms, inv_rms, mask_b32);
    asc_div(inv_rms, one, inv_rms, mask_b32);
    auto s_ptr = sum_f32;
    auto w_ptr = weight_f32;
    auto o_ptr = out_bf16;
    uint32_t ch = 0;
    for (; ch + 4 * kVecF32 <= kHidden; ch += 4 * kVecF32) {
        vector_float v0, v1, v2, v3, w0, w1, w2, w3;
        vector_bfloat16_t p0, p1, p2, p3;
        asc_loadalign_postupdate(v0, s_ptr, kVecF32);
        asc_loadalign_postupdate(v1, s_ptr, kVecF32);
        asc_loadalign_postupdate(v2, s_ptr, kVecF32);
        asc_loadalign_postupdate(v3, s_ptr, kVecF32);
        asc_loadalign_postupdate(w0, w_ptr, kVecF32);
        asc_loadalign_postupdate(w1, w_ptr, kVecF32);
        asc_loadalign_postupdate(w2, w_ptr, kVecF32);
        asc_loadalign_postupdate(w3, w_ptr, kVecF32);
        asc_mul(v0, v0, inv_rms, mask_b32);
        asc_mul(v1, v1, inv_rms, mask_b32);
        asc_mul(v2, v2, inv_rms, mask_b32);
        asc_mul(v3, v3, inv_rms, mask_b32);
        asc_mul(v0, v0, w0, mask_b32);
        asc_mul(v1, v1, w1, mask_b32);
        asc_mul(v2, v2, w2, mask_b32);
        asc_mul(v3, v3, w3, mask_b32);
        asc_float2bfloat16_rn(p0, v0, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(p1, v1, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(p2, v2, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(p3, v3, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p0), mask_b32);
        o_ptr += kVecF32;
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p1), mask_b32);
        o_ptr += kVecF32;
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p2), mask_b32);
        o_ptr += kVecF32;
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p3), mask_b32);
        o_ptr += kVecF32;
    }
    for (; ch < kHidden; ch += 2 * kVecF32) {
        vector_float v0, v1, w0, w1;
        vector_bfloat16_t p0, p1;
        asc_loadalign_postupdate(v0, s_ptr, kVecF32);
        asc_loadalign_postupdate(v1, s_ptr, kVecF32);
        asc_loadalign_postupdate(w0, w_ptr, kVecF32);
        asc_loadalign_postupdate(w1, w_ptr, kVecF32);
        asc_mul(v0, v0, inv_rms, mask_b32);
        asc_mul(v1, v1, inv_rms, mask_b32);
        asc_mul(v0, v0, w0, mask_b32);
        asc_mul(v1, v1, w1, mask_b32);
        asc_float2bfloat16_rn(p0, v0, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(p1, v1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p0), mask_b32);
        o_ptr += kVecF32;
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(o_ptr), reinterpret_cast<vector_float&>(p1), mask_b32);
        o_ptr += kVecF32;
    }
}
#endif

template <bool kHasShared>
__simd_vf__ inline void vf_combine_reduce_rms_sentinel(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ bfloat16_t* output,
    uint32_t num_routed,
    uint32_t num_channels,
    __ubuf__ float* row_square_sum,
    __ubuf__ uint16_t* status) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_uint16_t smax0, smax1;
    asc_duplicate_scalar(smax0, uint16_t{0});
    asc_duplicate_scalar(smax1, uint16_t{0});
    vector_float square_sum;
    asc_duplicate_scalar(square_sum, 0.0f);
    auto output_ptr = output;

    for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
        vector_float sum0, sum1;
        auto input_ptr = inputs + channel_idx;
        if (num_routed > 0) {
            vector_bfloat16_t first;
            asc_loadalign_postupdate(first, input_ptr, num_channels);
            asc_max(smax0, smax0, reinterpret_cast<vector_uint16_t&>(first), mask_b16);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0),
                      reinterpret_cast<vector_bfloat16_t&>(sum1), zero_bf16, first);
            uint32_t r = 1;
            for (; r + 1 < num_routed; r += 2) {
                vector_bfloat16_t va, vb;
                vector_float f0, f1, g0, g1;
                asc_loadalign_postupdate(va, input_ptr, num_channels);
                asc_loadalign_postupdate(vb, input_ptr, num_channels);
                asc_max(smax1, smax1, reinterpret_cast<vector_uint16_t&>(va), mask_b16);
                asc_max(smax0, smax0, reinterpret_cast<vector_uint16_t&>(vb), mask_b16);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                          reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, va);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(g0),
                          reinterpret_cast<vector_bfloat16_t&>(g1), zero_bf16, vb);
                asc_add(sum0, sum0, f0, mask_b32);
                asc_add(sum1, sum1, f1, mask_b32);
                asc_add(sum0, sum0, g0, mask_b32);
                asc_add(sum1, sum1, g1, mask_b32);
            }
            if (r < num_routed) {
                vector_bfloat16_t v;
                vector_float v0, v1;
                asc_loadalign_postupdate(v, input_ptr, num_channels);
                asc_max(smax1, smax1, reinterpret_cast<vector_uint16_t&>(v), mask_b16);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(v0),
                          reinterpret_cast<vector_bfloat16_t&>(v1), zero_bf16, v);
                asc_add(sum0, sum0, v0, mask_b32);
                asc_add(sum1, sum1, v1, mask_b32);
            }
        } else {
            asc_duplicate_scalar(sum0, 0.0f);
            asc_duplicate_scalar(sum1, 0.0f);
        }
        if constexpr (kHasShared) {
            vector_bfloat16_t sh;
            vector_float sh0, sh1;
            asc_loadalign(sh, input_ptr);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sh0),
                      reinterpret_cast<vector_bfloat16_t&>(sh1), zero_bf16, sh);
            asc_add(sum0, sum0, sh0, mask_b32);
            asc_add(sum1, sum1, sh1, mask_b32);
        }
        vector_bfloat16_t output0, output1;
        asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output0), mask_b32);
        output_ptr += kNumChannelsPerVector / 2;
        asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(output_ptr), reinterpret_cast<vector_float&>(output1), mask_b32);
        output_ptr += kNumChannelsPerVector / 2;
        asc_bfloat162float(sum0, output0, mask_b16, ASC_POSITION_EVEN);
        asc_bfloat162float(sum1, output1, mask_b16, ASC_POSITION_EVEN);
        asc_mul(sum0, sum0, sum0, mask_b32);
        asc_add(square_sum, square_sum, sum0, mask_b32);
        asc_mul(sum1, sum1, sum1, mask_b32);
        asc_add(square_sum, square_sum, sum1, mask_b32);
    }
    asc_storealign(row_square_sum, square_sum, mask_b32);
    asc_max(smax0, smax0, smax1, mask_b16);
    asc_reduce_max(smax0, smax0, mask_b16);
    asc_storealign_1st(status, smax0, 0);
}

template <bool kCheckSentinel, bool kAllRoutesValid>
__simd_callee__ inline void accumulate_sglang_route_sentinel(
    __ubuf__ bfloat16_t*& input,
    uint32_t row,
    uint32_t num_routed,
    uint32_t num_channels,
    float weight,
    const vector_bfloat16_t& zero_bf16,
    vector_uint16_t& sentinel_max,
    vector_float& sum0,
    vector_float& sum1) {
    if constexpr (!kAllRoutesValid) {
        if (row >= num_routed) {
            return;
        }
    }
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t value;
    vector_float value0, value1;
    asc_loadalign_postupdate(value, input, num_channels);
    if constexpr (kCheckSentinel) {
        asc_max(sentinel_max, sentinel_max, reinterpret_cast<vector_uint16_t&>(value), mask_b16);
    }
    asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0),
              reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
    asc_mul_scalar(value0, value0, weight, mask_b32);
    asc_mul_scalar(value1, value1, weight, mask_b32);
    asc_add(sum0, sum0, value0, mask_b32);
    asc_add(sum1, sum1, value1, mask_b32);
}

template <bool kHasShared, bool kCheckSentinel, bool kAllRoutesValid, typename... RouteWeights>
__simd_callee__ inline void combine_reduce_sentinel_vec(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ bfloat16_t*& output_ptr,
    uint32_t channel_idx,
    uint32_t num_routed,
    uint32_t num_channels,
    const vector_bfloat16_t& zero_bf16,
    vector_uint16_t& sentinel_max0,
    vector_uint16_t& sentinel_max1,
    RouteWeights... route_weights) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_float sum0, sum1;
    auto input_ptr = inputs + channel_idx;
    if constexpr (sizeof...(route_weights) > 0) {
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
        uint32_t row = 0;
        (accumulate_sglang_route_sentinel<kCheckSentinel, kAllRoutesValid>(
             input_ptr, row++, num_routed, num_channels, route_weights, zero_bf16, sentinel_max0, sum0, sum1),
         ...);
        vector_bfloat16_t rounded0, rounded1;
        asc_float2bfloat16_rn(rounded0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(rounded1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_bfloat162float(sum0, rounded0, mask_b16, ASC_POSITION_EVEN);
        asc_bfloat162float(sum1, rounded1, mask_b16, ASC_POSITION_EVEN);
        asc_mul_scalar(sum0, sum0, kSGLangRoutedScale, mask_b32);
        asc_mul_scalar(sum1, sum1, kSGLangRoutedScale, mask_b32);
    } else if (num_routed > 0) {
        vector_bfloat16_t first;
        asc_loadalign_postupdate(first, input_ptr, num_channels);
        if constexpr (kCheckSentinel) {
            asc_max(sentinel_max0, sentinel_max0, reinterpret_cast<vector_uint16_t&>(first), mask_b16);
        }
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0),
                  reinterpret_cast<vector_bfloat16_t&>(sum1), zero_bf16, first);
        uint32_t input_idx = 1;
        for (; input_idx + 1 < num_routed; input_idx += 2) {
            vector_bfloat16_t va, vb;
            vector_float f0, f1, g0, g1;
            asc_loadalign_postupdate(va, input_ptr, num_channels);
            asc_loadalign_postupdate(vb, input_ptr, num_channels);
            if constexpr (kCheckSentinel) {
                asc_max(sentinel_max1, sentinel_max1, reinterpret_cast<vector_uint16_t&>(va), mask_b16);
                asc_max(sentinel_max0, sentinel_max0, reinterpret_cast<vector_uint16_t&>(vb), mask_b16);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(f0),
                      reinterpret_cast<vector_bfloat16_t&>(f1), zero_bf16, va);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(g0),
                      reinterpret_cast<vector_bfloat16_t&>(g1), zero_bf16, vb);
            asc_add(sum0, sum0, f0, mask_b32);
            asc_add(sum1, sum1, f1, mask_b32);
            asc_add(sum0, sum0, g0, mask_b32);
            asc_add(sum1, sum1, g1, mask_b32);
        }
        if (input_idx < num_routed) {
            vector_bfloat16_t value;
            vector_float value0, value1;
            asc_loadalign_postupdate(value, input_ptr, num_channels);
            if constexpr (kCheckSentinel) {
                asc_max(sentinel_max1, sentinel_max1, reinterpret_cast<vector_uint16_t&>(value), mask_b16);
            }
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0),
                      reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
            asc_add(sum0, sum0, value0, mask_b32);
            asc_add(sum1, sum1, value1, mask_b32);
        }
    } else {
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
    }
    if constexpr (kHasShared) {
        vector_bfloat16_t value;
        vector_float value0, value1;
        asc_loadalign(value, input_ptr);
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
}

template <bool kHasShared, bool kCheck512BOnly = false, bool kAllRoutesValid = false, typename... RouteWeights>
__simd_vf__ inline void vf_combine_reduce_sentinel(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ bfloat16_t* output,
    uint32_t num_routed,
    uint32_t num_channels,
    __ubuf__ uint16_t* status,
    uint32_t status_idx,
    RouteWeights... route_weights) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_uint16_t sentinel_max0, sentinel_max1;
    asc_duplicate_scalar(sentinel_max0, uint16_t{0});
    asc_duplicate_scalar(sentinel_max1, uint16_t{0});
    auto output_ptr = output;
    if constexpr (kCheck512BOnly) {
        for (uint32_t ch = 0; ch < num_channels; ch += 2 * kNumChannelsPerVector) {
            combine_reduce_sentinel_vec<kHasShared, false, kAllRoutesValid>(
                inputs, output_ptr, ch, num_routed, num_channels, zero_bf16, sentinel_max0, sentinel_max1, route_weights...);
            combine_reduce_sentinel_vec<kHasShared, true, kAllRoutesValid>(
                inputs, output_ptr, ch + kNumChannelsPerVector, num_routed, num_channels, zero_bf16, sentinel_max0, sentinel_max1, route_weights...);
        }
    } else {
        for (uint32_t ch = 0; ch < num_channels; ch += kNumChannelsPerVector) {
            combine_reduce_sentinel_vec<kHasShared, true, kAllRoutesValid>(
                inputs, output_ptr, ch, num_routed, num_channels, zero_bf16, sentinel_max0, sentinel_max1, route_weights...);
        }
    }
    asc_max(sentinel_max0, sentinel_max0, sentinel_max1, mask_b16);
    asc_reduce_max(sentinel_max0, sentinel_max0, mask_b16);
    asc_storealign_1st(status, sentinel_max0, static_cast<int32_t>(status_idx));
}

struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = 32;
    uint32_t aiv_idx = 0;
    uint32_t token_idx = 0;
    uint32_t channel_idx = 0;
    uint32_t stage_idx = 0;
    uint32_t out_stage = 0;
    uint32_t speculative = 1;
    uint32_t routed_preloaded = 0;
    uint32_t num_remaining_tokens = 0;
    uint32_t shared_output_ready = 0;
    uint32_t blocking_rank_idx = 0;
    uint64_t active_routed_mask = 0;
    uint64_t combine_ready_prefix[kWs.config.num_ranks]{};
    uint32_t reduced_token_mask[cdiv(kWs.config.num_max_tokens_per_rank, kNumAIVs * kNumBitsPerWord)]{};
};

inline constexpr bool kCanFastRMSNormSentinel =
    kLowLatency && kHasRMSNorm && kUseSentinelCombine &&
    (kWs.config.num_topk + (kHasSharedExperts ? 1u : 0u) < 32u) &&
    (kSentinelHeaderBytes + (kWs.config.num_topk + (kHasSharedExperts ? 1u : 0u)) * kWs.config.hidden * sizeof(bfloat16_t) +
     2u * kWs.config.hidden * sizeof(float) + 256u + 2u * kWs.config.hidden * sizeof(bfloat16_t) <= UBSizeBytes);

inline constexpr bool kCanFastRMSNormSentinelHalfDB =
    kRmsSentinelHalfDb && kCanFastRMSNormSentinel &&
    ((kWs.config.hidden * sizeof(bfloat16_t)) % 1024u == 0) &&
    ((kWs.config.hidden / 2u) % (2u * (sizeof(vector_bfloat16_t) / sizeof(bfloat16_t))) == 0);

inline constexpr uint32_t kFastTailProbeAddrConst =
    kSentinelHeaderBytes + kNumCombineInputs * kWs.config.hidden * sizeof(bfloat16_t) +
    2u * kWs.config.hidden * sizeof(float) + static_cast<uint32_t>(sizeof(vector_float)) +
    2u * kWs.config.hidden * sizeof(bfloat16_t);
inline constexpr uint32_t kPreReduceSum1Addr =
    kFastTailProbeAddrConst + kWs.config.num_topk * kDataBlockBytes;
inline constexpr bool kCanAiv0StaticPreReduce =
    (TL_S4_OPT_AIV0_PREREDUCE != 0) && kCanFastRMSNormSentinelHalfDB && kHasSharedExperts &&
    (kPreReduceSum1Addr + kWs.config.hidden * sizeof(float) <= UBSizeBytes);

inline constexpr uint32_t kFinalRMSNormEnd =
    UBSizeBytes - ((kLowLatency && !kSentinel) ? static_cast<uint32_t>(sizeof(vector_float)) : 0u);

inline constexpr bool kCanHalfTailNoRMS =
    kLowLatency && !kHasRMSNorm && !kSentinel && (kNumCombineInputs < 32u) &&
    (kWs.config.hidden % (2u * (sizeof(vector_bfloat16_t) / sizeof(bfloat16_t))) == 0) &&
    (kNumReduceStages * kNumCombineInputs * kWs.config.hidden * sizeof(bfloat16_t) <= UBSizeBytes - kDataBlockBytes);

inline constexpr uint32_t kFinalRMSHalfPreload =
    (kLowLatency && !kSentinel && kHasRMSNorm && kNumCombineInputs < 32 &&
     (kWs.config.num_max_tokens_per_rank > kNumAIVs) &&
     (kWs.config.hidden % (2u * (sizeof(vector_bfloat16_t) / sizeof(bfloat16_t))) == 0) &&
     ((kFinalRMSNormEnd - 2u * kWs.config.hidden * sizeof(bfloat16_t) - sizeof(vector_float)) /
          (kNumCombineInputs * (kWs.config.hidden / 2u) * sizeof(bfloat16_t)) >= 2u))
        ? 2u
        : 1u;

__aicore__ constexpr uint32_t combine_meta_row_bytes() {
    return aligned(static_cast<uint32_t>(kWs.config.num_topk * sizeof(uint32_t)), kDataBlockBytes);
}

__aicore__ constexpr uint32_t combine_tail_probe_row_bytes() {
    return kWs.config.num_topk * kDataBlockBytes;
}

__aicore__ constexpr uint32_t combine_sentinel_base_addr() {
    return kSentinelHeaderBytes + kCombinePendingWindow * (combine_meta_row_bytes() + combine_tail_probe_row_bytes());
}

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
    if constexpr (kSentinel) {
        constexpr uint32_t kBase = combine_sentinel_base_addr();
        constexpr uint32_t kEnd = UBSizeBytes;
        constexpr uint32_t kStageBytes = make_reduce_buffer<true>(kBase, kEnd).size_per_stage();
        constexpr uint32_t kFit = (kStageBytes && kBase < kEnd) ? (kEnd - kBase) / kStageBytes : 0;
        return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
    } else {
        constexpr uint32_t kEnd = UBSizeBytes - kDataBlockBytes;
        constexpr uint32_t kStageBytes = make_reduce_buffer<true>(0, kEnd).size_per_stage();
        constexpr uint32_t kFit = kStageBytes ? kEnd / kStageBytes : 0;
        return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
    }
}

inline constexpr bool kCanHalfTailSentinelNoRMS =
    kSentinel && !kHasRMSNorm && (kNumCombineInputs < 32u) &&
    (make_reduce_buffer<true>(combine_sentinel_base_addr(), UBSizeBytes).shape_n >= kWs.config.hidden) &&
    (final_reduce_stages() > 0u) &&
    ((kWs.config.hidden * sizeof(bfloat16_t)) % 1024u == 0) &&
    ((kWs.config.hidden / 2u) % (2u * (sizeof(vector_bfloat16_t) / sizeof(bfloat16_t))) == 0);

template <bool kFinalCombine = false, uint32_t kPreloadStages = 0, uint32_t kChannelSplit = 1, typename slot_t = void>
__aicore__ inline bool advance_combine_reduce(
    __gm__ uint8_t* buffer,
    __gm__ bfloat16_t* output,
    uint32_t num_tokens,
    uint64_t active_bank,
    CombineReduceState& state,
    const ub_ptr<bfloat16_t>& ub_reduce_inputs,
    float rms_eps,
    __gm__ bfloat16_t* rms_weight,
    uint32_t num_steps,
    slot_t* slots = nullptr,
    __ubuf__ uint16_t* ub_sentinel_status = nullptr,
    __ubuf__ uint32_t* ub_token_meta = nullptr,
    __ubuf__ uint8_t* ub_tail_probe = nullptr,
    uint32_t* next_slot_ptr = nullptr,
    int64_t* prof_raw = nullptr) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kRowEnd = (kFinalCombine && kHasRMSNorm && !kSentinel) ? kFinalRMSNormEnd : UBSizeBytes;
    constexpr ub_ptr<bfloat16_t> ub_output_row(1, kConfig.hidden, kRowEnd - kConfig.hidden * sizeof(bfloat16_t));
    constexpr ub_ptr<float> ub_square_sum(1, sizeof(vector_float) / sizeof(float), ub_output_row.addr - sizeof(vector_float));
    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWs.combine_input.get_ptr(buffer, active_bank * kWs.combine_bank_elems);
    const auto shared_output = kWs.shared_output.get_ptr(buffer);
    auto& stage_idx = state.stage_idx;

    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels, uint32_t valid_routes) __aicore__ {
        if (channel_base == 0u) {
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvCombineRecvTokenStart, token_idx, 0u, valid_routes);
        }
        notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        const auto ub_inputs = ub_reduce_inputs[reduce_stage_idx].ptr();
        __ubuf__ bfloat16_t* ub_output = kHasRMSNorm ? (ub_output_row.ptr() + channel_base) : ub_inputs;
        wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        if constexpr (kHasRMSNorm) {
            if (channel_base == 0) {
                wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
            }
        }
        if constexpr (kSGLangSharedExpert) {
            const auto route_weights = kWs.input.topk_weights.get_ptr(buffer, token_idx * kConfig.num_topk);
            with_sglang_route_weights(route_weights, valid_routes, s4_make_index_sequence<kConfig.num_topk>{},
                [&]<bool kAllRoutesValid>(auto... weights) __aicore__ {
                    vf_combine_reduce_sglang<kAllRoutesValid>(ub_inputs, ub_output, num_inputs - 1, num_channels, weights...);
                });
        } else {
            vf_combine_reduce<kHasRMSNorm>(ub_inputs, ub_output, num_inputs, num_channels, ub_square_sum.ptr(), channel_base == 0);
        }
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
        if constexpr (kSentinel && !kHasRMSNorm) {
            static_assert(kPreloadStages <= kSentinelStatusBytes / sizeof(uint16_t));
            constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
            constexpr uint64_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;
            if constexpr (kHasSharedExperts) {
                if (state.num_remaining_tokens > 0 && !state.shared_output_ready) {
                    return false;
                }
            }
            if (state.num_remaining_tokens == 0) {
                return true;
            }
            auto& pending = *slots;
            constexpr uint32_t kMetaRowBytes = combine_meta_row_bytes();
            constexpr uint32_t kMetaRowU32s = kMetaRowBytes / sizeof(uint32_t);
            constexpr uint32_t kTailProbeRowBytes = combine_tail_probe_row_bytes();
            const uint32_t tail_start = (num_tokens / kNumAIVs) * kNumAIVs;
            const uint32_t tail_rem = num_tokens - tail_start;
            const bool half_tail =
                kCanHalfTailSentinelNoRMS && kFinalCombine && (tail_start > 0u) && (tail_rem > 0u) && (tail_rem <= kNumAIVs / 2u);
            const uint32_t token_limit = half_tail ? (tail_start + kNumAIVs) : num_tokens;
            const auto refill_one = [&]() __aicore__ {
                if (half_tail && state.token_idx >= tail_start) {
                    const uint32_t half_idx = state.aiv_idx & (kNumAIVs / 2u - 1u);
                    state.token_idx = tail_start + kNumAIVs;
                    if (half_idx >= tail_rem) {
                        return;
                    }
                    const uint32_t htok = tail_start + half_idx;
                    uint32_t valid = uint32_t{kHasSharedExperts ? 1u : 0u} << kConfig.num_topk;
                    uint64_t meta64 = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kConfig.num_topk; ++i) {
                        const uint32_t tk = htok * kConfig.num_topk + i;
                        if (i == 0 || (tk & 1u) == 0) {
                            meta64 = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, tk & ~1u));
                        }
                        if (static_cast<uint32_t>(meta64 >> (32u * (tk & 1u))) != ~uint32_t{0}) {
                            valid |= 1u << i;
                        }
                    }
                    const uint32_t routed_valid = valid & kRoutedMask;
                    const uint16_t hch_idx = static_cast<uint16_t>((state.aiv_idx < kNumAIVs / 2u) ? 0u : (kConfig.hidden / 2u));
                    const uint16_t hch_len = static_cast<uint16_t>(kConfig.hidden / 2u);
                    pending.items[pending.count++] = {htok, valid, pending.speculative ? 0u : routed_valid, hch_idx, hch_len};
                    return;
                }
                if (pending.meta_waiting) {
                    wait<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                    pending.meta_waiting = false;
                }
                if (pending.meta_pos == pending.meta_loaded) {
                    const uint32_t full_limit = half_tail ? tail_start : num_tokens;
                    const uint32_t rem_to_load = cdiv(full_limit - state.token_idx, kNumAIVs);
                    const uint32_t batch = s4_min(rem_to_load, kCombinePendingWindow);
                    asc_copy_gm2ub_align(
                        ub_token_meta,
                        kWs.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk),
                        batch, kConfig.num_topk * sizeof(uint32_t), 0, 0, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP,
                        static_cast<uint64_t>(kNumAIVs) * kConfig.num_topk * sizeof(uint32_t), kMetaRowBytes);
                    notify<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                    wait<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                    pending.meta_loaded = batch;
                    pending.meta_pos = 0;
                }
                const auto meta_row = reinterpret_cast<__ubuf__ volatile uint32_t*>(ub_token_meta + pending.meta_pos * kMetaRowU32s);
                ++pending.meta_pos;
                uint32_t valid = uint32_t{kHasSharedExperts ? 1u : 0u} << kConfig.num_topk;
                #pragma unroll
                for (uint32_t i = 0; i < kConfig.num_topk; ++i) {
                    if (meta_row[i] != ~uint32_t{0}) {
                        valid |= 1u << i;
                    }
                }
                const uint32_t routed_valid = valid & kRoutedMask;
                pending.items[pending.count++] = {
                    state.token_idx, valid, pending.speculative ? 0u : routed_valid,
                    uint16_t{0}, static_cast<uint16_t>(kConfig.hidden)};
                state.token_idx += kNumAIVs;
            };
            while (pending.count < kPreloadStages && state.token_idx < token_limit) {
                refill_one();
            }
            constexpr bool kCheck512BOnly = kCombineUrma && (kRowBytes % 512 == 0);
            uint32_t ring_item[kPreloadStages];
            uint32_t ring_stage[kPreloadStages];
            uint32_t ring_head = 0, ring_tail = 0, ring_count = 0, in_ring_mask = 0;

            const auto probe_pending_tails = [&](uint32_t begin_idx) __aicore__ {
                uint32_t probe_mask = 0;
                for (uint32_t idx = begin_idx; idx < pending.count; ++idx) {
                    const auto& item = pending.items[idx];
                    if (item.tok == ~0u || ((in_ring_mask >> idx) & 1u) != 0 || item.tail_pending == 0) {
                        continue;
                    }
                    const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                        combine_input + kConfig.get_combine_m_idx(0, item.tok) * kConfig.hidden + item.ch_idx + item.ch_len) - kDataBlockBytes;
                    asc_copy_gm2ub_align(
                        ub_tail_probe + idx * kTailProbeRowBytes, tail_src,
                        kConfig.num_topk, kDataBlockBytes, 0, 0, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, kRouteStrideBytes, kDataBlockBytes);
                    probe_mask |= 1u << idx;
                }
                if (probe_mask == 0) {
                    return;
                }
                notify<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                wait<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                for (uint32_t m_idx = probe_mask; m_idx != 0; m_idx &= m_idx - 1u) {
                    const uint32_t idx = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(m_idx)));
                    auto& item = pending.items[idx];
                    const auto probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_tail_probe + idx * kTailProbeRowBytes);
                    constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                    for (uint32_t m = item.tail_pending; m != 0; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(m)));
                        if (probe_u64[i * kU64PerBlock + (kU64PerBlock - 1)] != kCombineSentinelU64) {
                            item.tail_pending &= ~(1u << i);
                        }
                    }
                }
            };
            probe_pending_tails(0);

            const auto launch_item = [&](uint32_t idx) __aicore__ -> bool {
                auto& item = pending.items[idx];
                if (item.tok == ~0u || ((in_ring_mask >> idx) & 1u) != 0 || item.tail_pending != 0) {
                    return false;
                }
                const uint32_t s = state.stage_idx;
                state.stage_idx = (s + 1 == kPreloadStages) ? 0u : s + 1u;
                ring_item[ring_tail] = idx;
                ring_stage[ring_tail] = s;
                ring_tail = (ring_tail + 1 == kPreloadStages) ? 0u : ring_tail + 1u;
                ++ring_count;
                in_ring_mask |= 1u << idx;
                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                const auto ub_inputs = ub_reduce_inputs[s].ptr();
                const uint32_t routed_valid = item.valid & kRoutedMask;
                const uint32_t num_routed = static_cast<uint32_t>(asc_popc(routed_valid));
                const uint32_t ch_idx = item.ch_idx;
                const uint32_t ch_len = item.ch_len;
                const uint64_t ch_bytes = static_cast<uint64_t>(ch_len) * sizeof(bfloat16_t);
                if (routed_valid == kRoutedMask) {
                    copy_gm_to_ub(ub_inputs, combine_input + kConfig.get_combine_m_idx(0, item.tok) * kConfig.hidden + ch_idx,
                                  kConfig.num_topk, ch_len, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                } else {
                    uint32_t dst_row = 0;
                    for (uint32_t m = routed_valid; m != 0; m &= m - 1u) {
                        const uint32_t i = static_cast<uint32_t>(asc_ffz(~static_cast<uint64_t>(m)));
                        copy_gm_to_ub(ub_inputs + dst_row * ch_len,
                                      combine_input + kConfig.get_combine_m_idx(i, item.tok) * kConfig.hidden + ch_idx,
                                      1, ch_len, ch_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        ++dst_row;
                    }
                }
                if constexpr (kHasSharedExperts) {
                    copy_gm_to_ub(ub_inputs + num_routed * ch_len,
                                  shared_output + static_cast<uint64_t>(item.tok) * kConfig.hidden + ch_idx,
                                  1, ch_len, ch_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                }
                notify<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                if constexpr (kSGLangSharedExpert) {
                    const auto route_weights = kWs.input.topk_weights.get_ptr(buffer, item.tok * kConfig.num_topk);
                    with_sglang_route_weights(route_weights, routed_valid, s4_make_index_sequence<kConfig.num_topk>{},
                        [&]<bool kAllRoutesValid>(auto... weights) __aicore__ {
                            vf_combine_reduce_sentinel<kHasSharedExperts, kCheck512BOnly, kAllRoutesValid>(
                                ub_inputs, ub_inputs, num_routed, ch_len, ub_sentinel_status, s, weights...);
                        });
                } else {
                    vf_combine_reduce_sentinel<kHasSharedExperts, kCheck512BOnly>(
                        ub_inputs, ub_inputs, num_routed, ch_len, ub_sentinel_status, s);
                }
                notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, s);
                notify<PIPE_V, PIPE_S>(kSentinelChecked, s);
                return true;
            };

            const auto issue_one = [&]() __aicore__ -> bool {
                const uint32_t count = pending.count;
                if (count > 0) {
                    uint32_t cursor = pending.cursor < count ? pending.cursor : 0u;
                    for (uint32_t step = 0; step < count; ++step) {
                        const uint32_t idx = cursor;
                        cursor = (cursor + 1 == count) ? 0u : cursor + 1u;
                        if (launch_item(idx)) {
                            pending.cursor = cursor;
                            return true;
                        }
                    }
                    pending.cursor = cursor;
                }
                if (pending.count < kCombinePendingWindow && state.token_idx < token_limit) {
                    if (pending.speculative) {
                        const uint32_t idx = pending.count;
                        refill_one();
                        if (idx < pending.count && launch_item(idx)) {
                            return true;
                        }
                    } else {
                        const uint32_t old_count = pending.count;
                        while (pending.count < kCombinePendingWindow && state.token_idx < token_limit) {
                            refill_one();
                        }
                        probe_pending_tails(old_count);
                        for (uint32_t idx = old_count; idx < pending.count; ++idx) {
                            if (launch_item(idx)) {
                                pending.cursor = (idx + 1 == pending.count) ? 0u : idx + 1u;
                                return true;
                            }
                        }
                    }
                }
                return false;
            };

            while (ring_count < kPreloadStages && issue_one()) {}
            const auto sentinel_status = reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status);
            uint32_t retired_this_call = 0;
            while (ring_count > 0) {
                const uint32_t idx = ring_item[ring_head];
                const uint32_t s = ring_stage[ring_head];
                ring_head = (ring_head + 1 == kPreloadStages) ? 0u : ring_head + 1u;
                --ring_count;
                in_ring_mask &= ~(1u << idx);
                wait<PIPE_V, PIPE_S>(kSentinelChecked, s);
                wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, s);
                auto& item = pending.items[idx];
                if (sentinel_status[s] != kCombineSentinelBF16) {
                    copy_ub_to_gm(output + static_cast<uint64_t>(item.tok) * kConfig.hidden + item.ch_idx,
                                  ub_reduce_inputs[s].ptr(), 1, item.ch_len, static_cast<uint64_t>(item.ch_len) * sizeof(bfloat16_t),
                                  asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                    notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    item.tok = ~0u;
                    --state.num_remaining_tokens;
                    if (++pending.streak >= kPreloadStages) {
                        pending.speculative = true;
                    }
                } else {
                    notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                    item.tail_pending = item.valid & kRoutedMask;
                    pending.speculative = false;
                    pending.streak = 0;
                }
                ++retired_this_call;
                if (retired_this_call < kCombinePendingWindow) {
                    while (ring_count < kPreloadStages && issue_one()) {}
                }
            }
            if (retired_this_call > 0) {
                for (uint32_t j = pending.count; j-- > 0;) {
                    if (pending.items[j].tok == ~0u) {
                        pending.items[j] = pending.items[--pending.count];
                    }
                }
                if (pending.cursor >= pending.count) {
                    pending.cursor = 0;
                }
            }
            return state.num_remaining_tokens == 0;
        } else if constexpr (kChannelSplit > 1u) {
            constexpr uint32_t kChunkCh = kConfig.hidden / kChannelSplit;
            uint32_t& next_slot = *next_slot_ptr;
            for (bool emitted = true; emitted && state.num_remaining_tokens > 0;) {
                emitted = false;
                for (uint32_t step = 0; step < kPreloadStages; ++step) {
                    const uint32_t s = (next_slot + step) % kPreloadStages;
                    auto& slot = slots[s];
                    if (slot.tok == ~uint32_t{0} && state.token_idx < num_tokens) {
                        if constexpr (kHasRMSNorm) {
                            wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, s);
                        } else {
                            wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                        }
                        uint32_t valid = uint32_t{kHasSharedExperts ? 1u : 0u} << kConfig.num_topk;
                        for (uint32_t i = 0; i < kConfig.num_topk; ++i) {
                            if ((slot.meta[i] = asc_load_dev(
                                     kWs.token_dst_metadata.get_ptr(buffer, state.token_idx * kConfig.num_topk + i))) !=
                                ~uint32_t{0}) {
                                valid |= 1u << i;
                            }
                        }
                        slot.tok = state.token_idx;
                        slot.ch_idx = state.channel_idx;
                        slot.valid = valid;
                        slot.pending = valid;
                        state.channel_idx += kChunkCh;
                        if (state.channel_idx == kConfig.hidden) {
                            state.channel_idx = 0;
                            state.token_idx += kNumAIVs;
                        }
                    }
                    for (uint32_t i = kNumCombineInputs; slot.pending && i-- > 0;) {
                        if ((slot.pending & (1u << i)) &&
                            (i == kConfig.num_topk ? (state.shared_output_ready != 0) : is_route_ready(slot.meta[i]))) {
                            const auto src = i < kConfig.num_topk
                                ? (combine_input + kConfig.get_combine_m_idx(i, slot.tok) * kConfig.hidden + slot.ch_idx)
                                : (shared_output + static_cast<uint64_t>(slot.tok) * kConfig.hidden + slot.ch_idx);
                            copy_gm_to_ub(
                                ub_reduce_inputs[s].ptr() +
                                    static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * kChunkCh,
                                src, 1, kChunkCh, kChunkCh * sizeof(bfloat16_t),
                                asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            slot.pending &= ~(1u << i);
                        }
                    }
                }
                if constexpr (kHasRMSNorm) {
                    auto& cur = slots[next_slot];
                    if (cur.tok != ~uint32_t{0} && cur.pending == 0) {
                        emit_chunk(next_slot, cur.tok, cur.ch_idx,
                                   static_cast<uint32_t>(asc_popc(cur.valid)), kChunkCh, cur.valid);
                        if (cur.ch_idx + kChunkCh == kConfig.hidden) {
                            --state.num_remaining_tokens;
                        }
                        cur.tok = ~uint32_t{0};
                        next_slot = (next_slot + 1u == kPreloadStages) ? 0u : (next_slot + 1u);
                        emitted = true;
                    }
                } else {
                    #pragma unroll
                    for (uint32_t s = 0; s < kPreloadStages; ++s) {
                        auto& slot = slots[s];
                        if (slot.tok != ~uint32_t{0} && slot.pending == 0) {
                            emit_chunk(s, slot.tok, slot.ch_idx,
                                       static_cast<uint32_t>(asc_popc(slot.valid)), kChunkCh, slot.valid);
                            if (slot.ch_idx + kChunkCh == kConfig.hidden) {
                                --state.num_remaining_tokens;
                            }
                            slot.tok = ~uint32_t{0};
                            emitted = true;
                        }
                    }
                }
            }
            return state.num_remaining_tokens == 0;
        } else {
            // Non-sentinel full-row preload path (EP8 MTE low-latency fast path, zero sentinel overhead)
            constexpr uint32_t kRoutedMask = (1u << kConfig.num_topk) - 1u;
            constexpr uint64_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;
            const uint32_t tail_start = (num_tokens / kNumAIVs) * kNumAIVs;
            const uint32_t tail_rem = num_tokens - tail_start;
            const bool half_tail = kCanHalfTailNoRMS && kFinalCombine && (tail_start > 0u) && (tail_rem > 0u) && (tail_rem <= kNumAIVs / 2u);
            for (bool emitted = true; emitted && state.num_remaining_tokens > 0;) {
                emitted = false;
                #pragma unroll
                for (uint32_t s = 0; s < kPreloadStages; ++s) {
                    auto& slot = slots[s];
                    if (slot.tok == ~uint32_t{0} && state.token_idx < num_tokens) {
                        uint32_t next_tok = ~uint32_t{0};
                        uint32_t next_ch_base = 0u;
                        uint32_t next_ch_len = kConfig.hidden;
                        if (half_tail && state.token_idx >= tail_start) {
                            const uint32_t half_idx = state.aiv_idx & (kNumAIVs / 2u - 1u);
                            if (half_idx < tail_rem) {
                                next_tok = tail_start + half_idx;
                                next_ch_base = (state.aiv_idx < kNumAIVs / 2u) ? 0u : (kConfig.hidden / 2u);
                                next_ch_len = kConfig.hidden / 2u;
                            }
                            state.token_idx = num_tokens;
                        } else {
                            next_tok = state.token_idx;
                            state.token_idx += kNumAIVs;
                            if (half_tail && state.token_idx >= tail_start) {
                                state.token_idx = tail_start;
                            }
                        }
                        if (next_tok != ~uint32_t{0}) {
                            if constexpr (kHasRMSNorm) {
                                wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, s);
                            } else {
                                wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
                            }
                            uint32_t valid = uint32_t{kHasSharedExperts ? 1u : 0u} << kConfig.num_topk;
                            for (uint32_t i = 0; i < kConfig.num_topk; ++i) {
                                if ((slot.meta[i] = asc_load_dev(
                                         kWs.token_dst_metadata.get_ptr(buffer, next_tok * kConfig.num_topk + i))) !=
                                    ~uint32_t{0}) {
                                    valid |= 1u << i;
                                }
                            }
                            slot.tok = next_tok;
                            slot.ch_idx = next_ch_base;
                            slot.ch_len = next_ch_len;
                            slot.valid = valid;
                            slot.pending = valid;
                        }
                    }
                    // Fast 1-shot 2D strided DMA when all routed slots are valid & already arrived
                    if ((slot.pending & kRoutedMask) == kRoutedMask) {
                        bool all_routed_ready = true;
                        #pragma unroll
                        for (uint32_t i = 0; i < kConfig.num_topk; ++i) {
                            if (!is_route_ready(slot.meta[i])) {
                                all_routed_ready = false;
                                break;
                            }
                        }
                        if (all_routed_ready) {
                            copy_gm_to_ub(
                                ub_reduce_inputs[s].ptr(),
                                combine_input + kConfig.get_combine_m_idx(0, slot.tok) * kConfig.hidden + slot.ch_idx,
                                kConfig.num_topk, slot.ch_len, kRouteStrideBytes,
                                asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            slot.pending &= ~kRoutedMask;
                        }
                    }
                    for (uint32_t i = kNumCombineInputs; slot.pending && i-- > 0;) {
                        if ((slot.pending & (1u << i)) &&
                            (i == kConfig.num_topk ? (state.shared_output_ready != 0) : is_route_ready(slot.meta[i]))) {
                            const auto src = i < kConfig.num_topk
                                ? (combine_input + kConfig.get_combine_m_idx(i, slot.tok) * kConfig.hidden + slot.ch_idx)
                                : (shared_output + static_cast<uint64_t>(slot.tok) * kConfig.hidden + slot.ch_idx);
                            copy_gm_to_ub(
                                ub_reduce_inputs[s].ptr() +
                                    static_cast<uint32_t>(asc_popc(slot.valid & ((1u << i) - 1u))) * slot.ch_len,
                                src, 1, slot.ch_len, slot.ch_len * sizeof(bfloat16_t),
                                asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            slot.pending &= ~(1u << i);
                        }
                    }
                    if (slot.tok != ~uint32_t{0} && slot.pending == 0) {
                        emit_chunk(s, slot.tok, slot.ch_idx, static_cast<uint32_t>(asc_popc(slot.valid)), slot.ch_len, slot.valid);
                        slot.tok = ~uint32_t{0};
                        --state.num_remaining_tokens;
                        emitted = true;
                    }
                }
            }
            return state.num_remaining_tokens == 0;
        }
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
        const bool fast_preloaded = kCanFastRMSNormSentinel && kFinalCombine && (state.routed_preloaded != 0);
        if (state.channel_idx == 0 && !fast_preloaded) {
            uint64_t valid_routed = 0;
            uint64_t metadata = 0;
            if constexpr (kCanFastRMSNormSentinel && kFinalCombine) {
                constexpr uint64_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
                constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;
                constexpr uint32_t kInputsEnd = kSentinelHeaderBytes + kNumCombineInputs * kConfig.hidden * sizeof(bfloat16_t);
                constexpr uint32_t kFastTailProbeAddr =
                    kInputsEnd + 2u * kConfig.hidden * sizeof(float) + static_cast<uint32_t>(sizeof(vector_float)) +
                    2u * kConfig.hidden * sizeof(bfloat16_t);
                constexpr bool kCanBatchedTailProbe = (kFastTailProbeAddr + kConfig.num_topk * kDataBlockBytes <= UBSizeBytes);
                if constexpr (kCanBatchedTailProbe) {
                    auto* ub_probe = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kFastTailProbeAddr));
                    const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                        combine_input + kConfig.get_combine_m_idx(0, token_idx) * kConfig.hidden + kConfig.hidden) - kDataBlockBytes;
                    asc_copy_gm2ub_align(
                        ub_probe, tail_src, kConfig.num_topk, kDataBlockBytes, 0, 0, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, kRouteStrideBytes, kDataBlockBytes);
                    notify<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                    uint32_t dst_ranks[kConfig.num_topk];
                    for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++topk_slot_idx) {
                        const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                        if (topk_slot_idx == 0 || token_topk_idx % 2 == 0) {
                            metadata = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                        }
                        const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                        dst_ranks[topk_slot_idx] = dst_metadata >> 24;
                        if (dst_metadata == ~uint32_t{0}) {
                            all_routes_valid = false;
                        } else {
                            valid_routed |= 1ull << topk_slot_idx;
                        }
                    }
                    wait<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                    constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                    const auto probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_probe);
                    for (uint64_t m = valid_routed; m != 0; m &= m - 1ull) {
                        const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                        if (probe_u64[k * kU64PerBlock + (kU64PerBlock - 1u)] == kCombineSentinelU64) {
                            state.blocking_rank_idx = dst_ranks[k];
                            state.token_idx = next_token_idx;
                            return false;
                        }
                    }
                    state.active_routed_mask = valid_routed;
                } else {
                    for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++topk_slot_idx) {
                        const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                        if (topk_slot_idx == 0 || token_topk_idx % 2 == 0) {
                            metadata = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                        }
                        const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                        if (dst_metadata == ~uint32_t{0}) {
                            all_routes_valid = false;
                        } else {
                            const auto row_ptr = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden;
                            const auto tail_ptr = reinterpret_cast<__gm__ uint64_t*>(row_ptr + kConfig.hidden) - 1;
                            if (asc_load_dev(tail_ptr) == kCombineSentinelU64) {
                                state.blocking_rank_idx = dst_metadata >> 24;
                                state.token_idx = next_token_idx;
                                return false;
                            }
                            valid_routed |= 1ull << topk_slot_idx;
                        }
                    }
                    state.active_routed_mask = valid_routed;
                }
            } else {
                for (uint32_t topk_slot_idx = 0; topk_slot_idx < kConfig.num_topk; ++topk_slot_idx) {
                    const uint32_t token_topk_idx = token_idx * kConfig.num_topk + topk_slot_idx;
                    if (topk_slot_idx == 0 || token_topk_idx % 2 == 0) {
                        metadata = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, token_topk_idx & ~1u));
                    }
                    const uint32_t dst_metadata = static_cast<uint32_t>(metadata >> (32 * (token_topk_idx % 2)));
                    if (dst_metadata == ~uint32_t{0}) {
                        all_routes_valid = false;
                    } else if constexpr (kSentinel) {
                        const auto row_ptr = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden;
                        const auto tail_ptr = reinterpret_cast<__gm__ uint64_t*>(row_ptr + kConfig.hidden) - 1;
                        if (asc_load_dev(tail_ptr) == kCombineSentinelU64) {
                            state.blocking_rank_idx = dst_metadata >> 24;
                            state.token_idx = next_token_idx;
                            return false;
                        }
                        valid_routed |= 1ull << topk_slot_idx;
                    } else if (!is_route_ready(dst_metadata)) {
                        state.token_idx = next_token_idx;
                        return false;
                    }
                }
                if constexpr (kSentinel) {
                    state.active_routed_mask = valid_routed;
                }
            }
        }

        // Ultra-fast single-chunk fused RMSNorm + 512B URMA Sentinel + Pre-Unpacked FP32 Weight + Double-Buffered Output
        if constexpr (kCanFastRMSNormSentinel && kFinalCombine) {
            constexpr uint64_t kRoutedMask64 = (1ull << kConfig.num_topk) - 1ull;
            constexpr uint64_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
            constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;
            constexpr bool kCheck512BOnly = kCombineUrma && (kRowBytes % 512 == 0);
            constexpr uint32_t kInputsEnd = kSentinelHeaderBytes + kNumCombineInputs * kConfig.hidden * sizeof(bfloat16_t);
            constexpr ub_ptr<float> ub_sum_f32(1, kConfig.hidden, kInputsEnd);
            constexpr ub_ptr<float> ub_weight_f32(1, kConfig.hidden, ub_sum_f32.offset(1));
            constexpr ub_ptr<float> ub_sq_fast(1, sizeof(vector_float) / sizeof(float), ub_weight_f32.offset(1));
            constexpr ub_ptr<bfloat16_t> ub_out_fast(1, kConfig.hidden, ub_sq_fast.offset(1));

            bool sentinel_hit = false;
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenGm2UbBegin, token_idx, 0u, 0u);
            if constexpr (kCanFastRMSNormSentinelHalfDB) {
                constexpr uint32_t kHalfH = kConfig.hidden / 2u;
                constexpr uint64_t kHalfBytes = static_cast<uint64_t>(kHalfH) * sizeof(bfloat16_t);
                constexpr ub_ptr<bfloat16_t> ub_half(kNumCombineInputs, kHalfH, kSentinelHeaderBytes);
                uint32_t num_routed = 0;
                if (fast_preloaded) {
                    state.routed_preloaded = 0;
                    num_routed = static_cast<uint32_t>(asc_popc(state.active_routed_mask));
                    if constexpr (kHasSharedExperts) {
                        copy_gm_to_ub(ub_half[0].ptr() + num_routed * kHalfH,
                                      shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden,
                                      1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    }
                    notify<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                    if constexpr (kHasSharedExperts) {
                        copy_gm_to_ub(ub_half[1].ptr() + num_routed * kHalfH,
                                      shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden + kHalfH,
                                      1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    }
                    notify<PIPE_MTE2, PIPE_V>(kReduceFull, 1);
                } else {
                    const auto load_half = [&](uint32_t s, uint32_t ch_off) __aicore__ -> uint32_t {
                        wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, s);
                        const auto dst_ub = ub_half[s].ptr();
                        uint32_t nr = 0;
                        if (state.active_routed_mask == kRoutedMask64) {
                            copy_gm_to_ub(dst_ub, combine_input + kConfig.get_combine_m_idx(0, token_idx) * kConfig.hidden + ch_off,
                                          kConfig.num_topk, kHalfH, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            nr = kConfig.num_topk;
                        } else {
                            for (uint64_t m = state.active_routed_mask; m != 0; m &= m - 1ull) {
                                const uint32_t topk_slot_idx = static_cast<uint32_t>(asc_ffz(~m));
                                copy_gm_to_ub(dst_ub + nr * kHalfH,
                                              combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + ch_off,
                                              1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                ++nr;
                            }
                        }
                        if constexpr (kHasSharedExperts) {
                            copy_gm_to_ub(dst_ub + nr * kHalfH,
                                          shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden + ch_off,
                                          1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        }
                        notify<PIPE_MTE2, PIPE_V>(kReduceFull, s);
                        return nr;
                    };
                    num_routed = load_half(0u, 0u);
                    (void)load_half(1u, kHalfH);
                }
                TL_S4_PROF_SYNC_MTE2(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenGm2UbEnd, token_idx, num_routed, 0u);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenVecRmsBegin, token_idx, 0u, 0u);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                vf_combine_reduce_rms_sentinel_f32_half<kHasSharedExperts, kCheck512BOnly, false>(
                    ub_half[0].ptr(), ub_sum_f32.ptr(), num_routed, kHalfH, ub_sq_fast.ptr(), ub_sentinel_status, 0u);
                notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, 1);
                vf_combine_reduce_rms_sentinel_f32_half<kHasSharedExperts, kCheck512BOnly, true>(
                    ub_half[1].ptr(), ub_sum_f32.ptr() + kHalfH, num_routed, kHalfH, ub_sq_fast.ptr(), ub_sentinel_status, 1u);
                notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 1);
                notify<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                wait<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                const auto st_ptr = reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status);
                sentinel_hit = (st_ptr[0] == kCombineSentinelBF16 || st_ptr[1] == kCombineSentinelBF16);
            } else {
                const auto ub_inputs = ub_reduce_inputs[0].ptr();
                uint32_t num_routed = 0;
                if (fast_preloaded) {
                    state.routed_preloaded = 0;
                    num_routed = static_cast<uint32_t>(asc_popc(state.active_routed_mask));
                } else {
                    wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                    if (state.active_routed_mask == kRoutedMask64) {
                        copy_gm_to_ub(ub_inputs, combine_input + kConfig.get_combine_m_idx(0, token_idx) * kConfig.hidden,
                                      kConfig.num_topk, kConfig.hidden, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        num_routed = kConfig.num_topk;
                    } else {
                        for (uint64_t m = state.active_routed_mask; m != 0; m &= m - 1ull) {
                            const uint32_t topk_slot_idx = static_cast<uint32_t>(asc_ffz(~m));
                            copy_gm_to_ub(ub_inputs + num_routed * kConfig.hidden,
                                          combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden,
                                          1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            ++num_routed;
                        }
                    }
                }
                if constexpr (kHasSharedExperts) {
                    copy_gm_to_ub(ub_inputs + num_routed * kConfig.hidden,
                                  shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden,
                                  1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                }
                notify<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                TL_S4_PROF_SYNC_MTE2(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenGm2UbEnd, token_idx, num_routed, 0u);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenVecRmsBegin, token_idx, 0u, 0u);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                vf_combine_reduce_rms_sentinel_f32<kHasSharedExperts, kCheck512BOnly>(
                    ub_inputs, ub_sum_f32.ptr(), num_routed, kConfig.hidden, ub_sq_fast.ptr(), ub_sentinel_status);
                notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                notify<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                wait<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                sentinel_hit = (reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status)[0] == kCombineSentinelBF16);
            }
            if (sentinel_hit) {
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenVecRmsEnd, token_idx, 1u, 0u);
                state.speculative = 0u;
                state.token_idx = next_token_idx;
                return false;
            }
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvCombineRecvTokenStart,
                          token_idx, 0u, static_cast<uint32_t>(state.active_routed_mask));
            const uint32_t os = state.out_stage;
            state.out_stage = os ^ 1u;
            wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty, os);
            vf_rms_norm_f32<kConfig.hidden>(ub_sum_f32.ptr(), ub_weight_f32.ptr(), ub_out_fast[os].ptr(), rms_eps, ub_sq_fast.ptr());
            notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, os);
            TL_S4_PROF_SYNC_V(prof_raw);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenVecRmsEnd, token_idx, 0u, 0u);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenUb2GmBegin, token_idx, os, 0u);
            wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, os);
            copy_ub_to_gm(output + static_cast<uint64_t>(token_idx) * kConfig.hidden,
                          ub_out_fast[os].ptr(), 1, kConfig.hidden, kRowBytes,
                          asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty, os);
            TL_S4_PROF_SYNC_MTE3(prof_raw);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenUb2GmEnd, token_idx, os, 0u);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvCombineRecvTokenDone,
                          token_idx, 0u, static_cast<uint32_t>(state.active_routed_mask));
            state.speculative = 1u;
            state.token_idx = next_token_idx;
            state.reduced_token_mask[word_idx] |= token_bit;
            --state.num_remaining_tokens;
            if (--num_steps == 0) {
                return state.num_remaining_tokens == 0;
            }
            continue;
        }
        // Fallback single-chunk fused RMSNorm + Sentinel path
        if constexpr (kSentinel && kFinalCombine && kHasRMSNorm && !kCanFastRMSNormSentinel) {
            if (num_chunk_channels == kConfig.hidden) {
                constexpr uint64_t kRoutedMask64 = (1ull << kConfig.num_topk) - 1ull;
                constexpr uint64_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
                constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;
                wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                const auto ub_inputs = ub_reduce_inputs[0].ptr();
                uint32_t num_routed = 0;
                if (state.active_routed_mask == kRoutedMask64) {
                    copy_gm_to_ub(ub_inputs, combine_input + kConfig.get_combine_m_idx(0, token_idx) * kConfig.hidden,
                                  kConfig.num_topk, kConfig.hidden, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    num_routed = kConfig.num_topk;
                } else {
                    for (uint64_t m = state.active_routed_mask; m != 0; m &= m - 1ull) {
                        const uint32_t topk_slot_idx = static_cast<uint32_t>(asc_ffz(~m));
                        copy_gm_to_ub(ub_inputs + num_routed * kConfig.hidden,
                                      combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden,
                                      1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        ++num_routed;
                    }
                }
                if constexpr (kHasSharedExperts) {
                    copy_gm_to_ub(ub_inputs + num_routed * kConfig.hidden,
                                  shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden,
                                  1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                }
                notify<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
                vf_combine_reduce_rms_sentinel<kHasSharedExperts>(
                    ub_inputs, ub_output_row.ptr(), num_routed, kConfig.hidden, ub_square_sum.ptr(), ub_sentinel_status);
                notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                notify<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                wait<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                if (reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status)[0] == kCombineSentinelBF16) {
                    notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
                    state.token_idx = next_token_idx;
                    return false;
                }
                constexpr ub_ptr<bfloat16_t> ub_weight(1, kConfig.hidden, ub_square_sum.addr - kConfig.hidden * sizeof(bfloat16_t));
                vf_rms_norm<kConfig.hidden>(ub_output_row.ptr(), ub_weight.ptr(), rms_eps, ub_square_sum.ptr());
                notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, 0);
                wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, 0);
                copy_ub_to_gm(output + static_cast<uint64_t>(token_idx) * kConfig.hidden,
                              ub_output_row.ptr(), 1, kConfig.hidden, kRowBytes,
                              asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
                state.token_idx = next_token_idx;
                state.reduced_token_mask[word_idx] |= token_bit;
                --state.num_remaining_tokens;
                if (--num_steps == 0) {
                    return state.num_remaining_tokens == 0;
                }
                continue;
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
            uint32_t valid_routes = 0;
            if constexpr (kSentinel) {
                valid_routes = static_cast<uint32_t>(state.active_routed_mask);
                for (uint64_t m = state.active_routed_mask; m != 0; m &= m - 1ull) {
                    const uint32_t topk_slot_idx = static_cast<uint32_t>(asc_ffz(~m));
                    const auto src = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base;
                    copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                                  src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++num_inputs;
                }
                if (num_inputs > 0) {
                    notify<PIPE_MTE2, PIPE_V>(kSentinelLoaded);
                    wait<PIPE_MTE2, PIPE_V>(kSentinelLoaded);
                    for (uint32_t r = 0; r < num_inputs; ++r) {
                        vf_check_sentinel(ub_reduce_inputs[stage_idx].ptr() + r * num_channels, num_channels, ub_sentinel_status, r);
                    }
                    notify<PIPE_V, PIPE_S>(kSentinelChecked);
                    wait<PIPE_V, PIPE_S>(kSentinelChecked);
                    const auto sentinel_status = reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status);
                    bool ready = true;
                    for (uint32_t r = 0; r < num_inputs; ++r) {
                        ready = ready && (sentinel_status[r] != kCombineSentinelBF16);
                    }
                    if (!ready) {
                        if constexpr (kHasRMSNorm) {
                            notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, stage_idx);
                        } else {
                            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);
                        }
                        return false;
                    }
                }
                if constexpr (kHasSharedExperts) {
                    copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                                  shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden + channel_base,
                                  1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++num_inputs;
                }
            } else {
                for (uint32_t topk_slot_idx = 0; topk_slot_idx < kNumCombineInputs; ++topk_slot_idx) {
                    if (!all_routes_valid && topk_slot_idx < kConfig.num_topk &&
                        asc_load_dev(kWs.token_dst_metadata.get_ptr(buffer, token_idx * kConfig.num_topk + topk_slot_idx)) == ~uint32_t{0}) {
                        continue;
                    }
                    if constexpr (kSGLangSharedExpert) {
                        if (topk_slot_idx < kConfig.num_topk) {
                            valid_routes |= (uint32_t{1} << topk_slot_idx);
                        }
                    }
                    const auto src = topk_slot_idx < kConfig.num_topk
                        ? (combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base)
                        : (shared_output + static_cast<uint64_t>(token_idx) * kConfig.hidden + channel_base);
                    copy_gm_to_ub(
                        ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                        src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    ++num_inputs;
                }
            }
            emit_chunk(stage_idx, token_idx, channel_base, num_inputs, num_channels, valid_routes);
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
    uint64_t active_bank,
    uint32_t prev_tokens,
    CombineReduceState& reduce,
    __gm__ bfloat16_t* rms_weight,
    float rms_eps,
    const epilogue_fn_t& poll_epilogue,
    int64_t* prof_raw = nullptr) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kRowBytes = kConfig.hidden * sizeof(bfloat16_t);
    constexpr bool kRMSHalfPreload = (!kSentinel) && (kFinalRMSHalfPreload > 1u);
    constexpr bool kRMSFullPreload =
        (!kSentinel) && !kRMSHalfPreload && kLowLatency && kHasRMSNorm && (kNumCombineInputs < 32) &&
        ((kNumCombineInputs + 2u) * kRowBytes + sizeof(vector_float) <= kFinalRMSNormEnd);
    constexpr bool kRMSPreload = kRMSHalfPreload || kRMSFullPreload;
    if constexpr (!kLowLatency || (kHasRMSNorm && !kRMSPreload)) {
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    } else if constexpr (kRMSPreload) {
        wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, 0);
    }
    if constexpr (kHasRMSNorm && !kLowLatency) {
        notify<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
        wait<PIPE_V, PIPE_MTE2>(kEarlyReduceReadsDone);
    }
    constexpr ub_ptr<uint16_t> ub_sentinel_status(1, kSentinelStatusBytes / sizeof(uint16_t), 0);
    constexpr uint32_t kMetaRowBytes = combine_meta_row_bytes();
    constexpr uint32_t kTailProbeRowBytes = combine_tail_probe_row_bytes();
    constexpr ub_ptr<uint32_t> ub_token_meta(kCombinePendingWindow, kMetaRowBytes / sizeof(uint32_t), kSentinelHeaderBytes);
    constexpr ub_ptr<uint8_t> ub_tail_probe(kCombinePendingWindow, kTailProbeRowBytes, ub_token_meta.offset(1));
    constexpr uint32_t kReduceBaseAddr = kSentinel ? (kHasRMSNorm ? kSentinelHeaderBytes : combine_sentinel_base_addr()) : 0u;
    constexpr uint32_t kEnd =
        kSentinel ? UBSizeBytes : (kHasRMSNorm ? kFinalRMSNormEnd : (UBSizeBytes - (kLowLatency ? kDataBlockBytes : 0u)));
    constexpr uint32_t kChannelSplit = kRMSHalfPreload ? kFinalRMSHalfPreload : 1u;
    constexpr bool kCanSingleChunkRMSNormSentinel =
        kSentinel && kHasRMSNorm && (kNumCombineInputs < 32) &&
        (kReduceBaseAddr + (kNumCombineInputs + 2u) * kRowBytes + sizeof(vector_float) <= UBSizeBytes);
    constexpr auto ub_reduce_inputs =
        (kChannelSplit > 1u)
            ? ub_ptr<bfloat16_t>(kNumCombineInputs, kConfig.hidden / kChannelSplit, 0)
            : ((kRMSFullPreload || kCanSingleChunkRMSNormSentinel)
                   ? ub_ptr<bfloat16_t>(kNumCombineInputs, kConfig.hidden, kReduceBaseAddr)
                   : make_reduce_buffer<true>(kReduceBaseAddr, kEnd));
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
    if constexpr (kHasRMSNorm) {
        constexpr uint32_t kWeightBytes = kConfig.hidden * sizeof(bfloat16_t);
        if constexpr (kCanFastRMSNormSentinel) {
            constexpr uint32_t kInputsEnd = kSentinelHeaderBytes + kNumCombineInputs * kConfig.hidden * sizeof(bfloat16_t);
            constexpr ub_ptr<float> ub_sum_f32(1, kConfig.hidden, kInputsEnd);
            constexpr ub_ptr<float> ub_weight_f32(1, kConfig.hidden, ub_sum_f32.offset(1));
            constexpr ub_ptr<float> ub_sq_fast(1, sizeof(vector_float) / sizeof(float), ub_weight_f32.offset(1));
            constexpr ub_ptr<bfloat16_t> ub_out_fast(1, kConfig.hidden, ub_sq_fast.offset(1));
            copy_gm_to_ub(ub_out_fast[0], rms_weight, kWeightBytes);
            notify<PIPE_MTE2, PIPE_V>(kReduceFull);
            wait<PIPE_MTE2, PIPE_V>(kReduceFull);
            vf_unpack_bf16_to_f32<kConfig.hidden>(ub_out_fast[0].ptr(), ub_weight_f32.ptr());
            notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty, 1);
        } else {
            constexpr ub_ptr<bfloat16_t> ub_weight(1, kConfig.hidden, kEnd - 2 * kWeightBytes - sizeof(vector_float));
            copy_gm_to_ub(ub_weight, rms_weight, kWeightBytes);
            if constexpr (!kRMSPreload) {
                notify<PIPE_MTE2, PIPE_V>(kReduceFull);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull);
            }
        }
    }
    constexpr uint32_t kRMSFit =
        kRMSPreload
            ? ((kFinalRMSNormEnd - 2u * kRowBytes - sizeof(vector_float)) / ub_reduce_inputs.size_per_stage())
            : 0u;
    constexpr uint32_t kPreloadStages =
        kSentinel
            ? ((!kHasRMSNorm && kNumCombineInputs < 32 && ub_reduce_inputs.shape_n >= kConfig.hidden) ? final_reduce_stages() : 0u)
            : (kRMSPreload
                   ? (kRMSFit < kMaxReduceStages ? kRMSFit : kMaxReduceStages)
                   : ((!kLowLatency || kHasRMSNorm || kNumCombineInputs >= 32 || ub_reduce_inputs.shape_n < kConfig.hidden)
                          ? 0u
                          : final_reduce_stages()));
    if constexpr (kRMSPreload && kPreloadStages > kNumReduceStages) {
        notify<PIPE_V, PIPE_MTE2, kPreloadStages - kNumReduceStages>(kReduceInputsEmpty, kNumReduceStages);
    }

    if constexpr (kSentinel) {
        struct PendingItem {
            uint32_t tok = ~0u, valid = 0, tail_pending = 0;
            uint16_t ch_idx = 0, ch_len = static_cast<uint16_t>(kConfig.hidden);
        };
        struct PendingState {
            PendingItem items[kPreloadStages ? kCombinePendingWindow : 1]{};
            uint32_t count = 0, cursor = 0, meta_loaded = 0, meta_pos = 0;
            bool meta_waiting = false;
            bool speculative = true;
            uint32_t streak = 0;
        } pending{};
        if constexpr (kPreloadStages > 0) {
            const uint32_t tail_start = (num_tokens / kNumAIVs) * kNumAIVs;
            const uint32_t tail_rem = num_tokens - tail_start;
            const bool half_tail = kCanHalfTailSentinelNoRMS && (tail_start > 0u) && (tail_rem > 0u) && (tail_rem <= kNumAIVs / 2u);
            const uint32_t full_wave_tokens = half_tail ? (tail_start / kNumAIVs) : reduce.num_remaining_tokens;
            if (full_wave_tokens > 0) {
                const uint32_t batch = s4_min(full_wave_tokens, kCombinePendingWindow);
                notify<PIPE_MTE3, PIPE_MTE2>(kTokenMetaUBEmpty);
                wait<PIPE_MTE3, PIPE_MTE2>(kTokenMetaUBEmpty);
                asc_copy_gm2ub_align(
                    ub_token_meta.ptr(),
                    kWs.token_dst_metadata.get_ptr(buffer, reduce.token_idx * kConfig.num_topk),
                    batch, kConfig.num_topk * sizeof(uint32_t), 0, 0, false,
                    asc_load_l2_cache_mode::NOTALLOC_KEEP,
                    static_cast<uint64_t>(kNumAIVs) * kConfig.num_topk * sizeof(uint32_t), kMetaRowBytes);
                notify<PIPE_MTE2, PIPE_S>(kTokenMetaFull);
                pending.meta_loaded = batch;
                pending.meta_waiting = true;
            }
        }

        // All 32 AIV0 cores asynchronously reset the inactive bank (active_bank ^ 1) while waiting for Shared GMM2
        const bool do_sentinel_reset = kCanAiv0StaticPreReduce ? (aiv_idx < kNumAICores) : ((aiv_idx & 1u) == 0);
        if (do_sentinel_reset && prev_tokens > 0) {
            const uint32_t core_idx = kCanAiv0StaticPreReduce ? aiv_idx : (aiv_idx >> 1);
            const uint32_t reset_tokens = s4_min(prev_tokens, kConfig.num_max_tokens_per_rank);
            const uint32_t reset_chunk = cdiv(reset_tokens, kNumAICores);
            const uint32_t reset_tok_begin = s4_min(core_idx * reset_chunk, reset_tokens);
            const uint32_t reset_tok_end = s4_min(reset_tok_begin + reset_chunk, reset_tokens);
            if (reset_tok_begin < reset_tok_end) {
                constexpr ub_ptr<uint8_t> ub_sentinel_block(1, sizeof(vector_uint32_t), kSentinelStatusBytes);
                notify<PIPE_MTE3, PIPE_V>(kSentinelUBReady);
                wait<PIPE_MTE3, PIPE_V>(kSentinelUBReady);
                vf_fill_sentinel<sizeof(vector_uint32_t)>(ub_sentinel_block.ptr<uint32_t>());
                notify<PIPE_V, PIPE_MTE3>(kSentinelFillDone);
                wait<PIPE_V, PIPE_MTE3>(kSentinelFillDone);
                const auto inactive_combine_input =
                    kWs.combine_input.get_ptr(buffer, (active_bank ^ 1ull) * kWs.combine_bank_elems);
                constexpr uint32_t kSentinelChunkBytes =
                    kCombineUrma
                        ? ((kRowBytes % 512 == 0) ? 512u : static_cast<uint32_t>(sizeof(vector_uint32_t)))
                        : ((!kHasRMSNorm && kRowBytes % kL2SectorBytes == 0) ? kL2SectorBytes : static_cast<uint32_t>(sizeof(vector_uint32_t)));
                constexpr uint32_t kSentinelWriteBytes =
                    kCombineUrma
                        ? ((kRowBytes % 512 == 0) ? kDataBlockBytes : static_cast<uint32_t>(sizeof(vector_uint32_t)))
                        : ((!kHasRMSNorm && kRowBytes % kL2SectorBytes == 0) ? kDataBlockBytes : static_cast<uint32_t>(sizeof(vector_uint32_t)));
                constexpr uint32_t kChunksPerRow = kRowBytes / kSentinelChunkBytes;
                constexpr uint32_t kMaxBurstRows = 65535u / kChunksPerRow;
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedSentinelResetBegin, reset_tok_begin, reset_tok_end, 0u);
                for (uint32_t reset_slot = 0; reset_slot < kConfig.num_topk; ++reset_slot) {
                    for (uint32_t tok = reset_tok_begin; tok < reset_tok_end; tok += kMaxBurstRows) {
                        const uint32_t rows = s4_min(reset_tok_end - tok, kMaxBurstRows);
                        const uint64_t m_idx = kConfig.get_combine_m_idx(reset_slot, tok);
                        const auto dst = reinterpret_cast<__gm__ uint8_t*>(inactive_combine_input + m_idx * kConfig.hidden) +
                                         (kSentinelChunkBytes - kSentinelWriteBytes);
                        asc_copy_ub2gm_align(
                            dst, ub_sentinel_block.ptr(),
                            static_cast<uint16_t>(rows * kChunksPerRow), kSentinelWriteBytes,
                            asc_store_l2_cache_mode::NOTALLOC_CLEAN, kSentinelChunkBytes, 0);
                    }
                }
                TL_S4_PROF_SYNC_MTE3(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedSentinelResetEnd, reset_tok_begin, reset_tok_end, 0u);
            }
        }
        if constexpr (!kHasRMSNorm) {
            notify<PIPE_MTE3, PIPE_MTE2, kPreloadStages ? kPreloadStages : kNumReduceStages>(kReduceEmpty);
        }

        const uint32_t num_shared_ready_cores = s4_min(cdiv(num_tokens, BLOCK_M) * kConfig.get_num_linear2_n_blocks(), kNumAICores);
#if TL_S4_OPT_AIV0_PREREDUCE
        if constexpr (kCanAiv0StaticPreReduce) {
            const bool is_aiv0_static = (aiv_idx < kNumAICores);
            constexpr uint64_t kRoutedMask64 = (1ull << kConfig.num_topk) - 1ull;
            constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;
            constexpr bool kCheck512BOnly = kCombineUrma && (kRowBytes % 512 == 0);
            constexpr uint32_t kHalfH = kConfig.hidden / 2u;
            constexpr uint64_t kHalfBytes = static_cast<uint64_t>(kHalfH) * sizeof(bfloat16_t);
            constexpr ub_ptr<bfloat16_t> ub_half(kNumCombineInputs, kHalfH, kSentinelHeaderBytes);
            constexpr uint32_t kInputsEnd = kSentinelHeaderBytes + kNumCombineInputs * kConfig.hidden * sizeof(bfloat16_t);
            constexpr ub_ptr<float> ub_sum0(1, kConfig.hidden, kInputsEnd);
            constexpr ub_ptr<float> ub_weight_f32(1, kConfig.hidden, ub_sum0.offset(1));
            constexpr ub_ptr<float> ub_sq_fast(1, sizeof(vector_float) / sizeof(float), ub_weight_f32.offset(1));
            constexpr ub_ptr<bfloat16_t> ub_out_fast(1, kConfig.hidden, ub_sq_fast.offset(1));
            constexpr ub_ptr<float> ub_sum1(1, kConfig.hidden, kPreReduceSum1Addr);
            auto* ub_probe_fast = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kFastTailProbeAddrConst));
            const auto combine_in = kWs.combine_input.get_ptr(buffer, active_bank * kWs.combine_bank_elems);
            const auto shared_output = kWs.shared_output.get_ptr(buffer);

            const uint32_t core_idx = is_aiv0_static ? aiv_idx : (aiv_idx - kNumAICores);
            uint32_t pre_tok[2]{aiv_idx, aiv_idx + kNumAIVs};
            uint64_t pre_valid_routed[2]{0ull, 0ull};
            uint32_t pre_target_mask = 0u;
            uint32_t pre_done_mask = 0u;
            uint32_t pre_claimed_mask = 0u;
            uint32_t pre_skip_mask = 0u;
            uint32_t probe_slot = 0u;
            const uint32_t tail_rem_64 = num_tokens % kNumAIVs;
            const bool use_steal = kOptReduceSteal && (num_tokens > kNumAIVs) && (num_tokens <= kNumAIVs + kNumAICores) &&
                                   (tail_rem_64 > 0u) && (tail_rem_64 <= kNumAICores);
            const bool use_hybrid_sharded = kOptHybridShardedReduce && !use_steal && (num_tokens > kNumAIVs);
            constexpr uint32_t kNumHybridShards = 8u;
            const uint32_t hybrid_my_shard = aiv_idx & (kNumHybridShards - 1u);
            const uint32_t hybrid_num_tail = (num_tokens > kNumAIVs) ? (num_tokens - kNumAIVs) : 0u;
            uint32_t hybrid_shard_off = 0u;
            uint32_t hybrid_active_tok = ~uint32_t{0};
            const auto hybrid_shard_limit = [&](uint32_t sh) __aicore__ -> uint32_t {
                return (hybrid_num_tail > sh) ? ((hybrid_num_tail - 1u - sh) / kNumHybridShards + 1u) : 0u;
            };
            const auto hybrid_shard_ctr = [&](uint32_t sh) __aicore__ -> __gm__ uint32_t* {
                return kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, sh);
            };
            const bool has_shared_tail = use_steal && (core_idx + kNumAIVs < num_tokens);
            const uint32_t shared_tail_tok = core_idx + kNumAIVs;
            auto* core_steal_ctr = kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, core_idx);
            uint32_t own_done = 0u;
            uint32_t tail_owned = 0u;
            uint32_t tail_done = has_shared_tail ? 0u : 1u;

            const auto probe_and_reduce_one = [&](uint32_t tok, bool is_preloaded, uint64_t preloaded_mask) __aicore__ -> bool {
                uint64_t valid_routed = preloaded_mask;
                if (!is_preloaded) {
                    const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                        combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden + kConfig.hidden) - kDataBlockBytes;
                    asc_copy_gm2ub_align(
                        ub_probe_fast, tail_src, kConfig.num_topk, kDataBlockBytes, 0, 0, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, kRouteStrideBytes, kDataBlockBytes);
                    notify<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                    valid_routed = 0ull;
                    uint64_t meta64 = 0ull;
                    uint32_t dst_ranks[kConfig.num_topk];
                    for (uint32_t k = 0; k < kConfig.num_topk; ++k) {
                        const uint32_t tk = tok * kConfig.num_topk + k;
                        if (k == 0 || (tk & 1u) == 0) {
                            meta64 = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, tk & ~1u));
                        }
                        const uint32_t dm = static_cast<uint32_t>(meta64 >> (32u * (tk & 1u)));
                        dst_ranks[k] = dm >> 24;
                        if (dm != ~uint32_t{0}) {
                            valid_routed |= 1ull << k;
                        }
                    }
                    wait<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                    constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                    const auto probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_probe_fast);
                    for (uint64_t m = valid_routed; m != 0; m &= m - 1ull) {
                        const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                        if (probe_u64[k * kU64PerBlock + (kU64PerBlock - 1u)] == kCombineSentinelU64) {
                            reduce.blocking_rank_idx = dst_ranks[k];
                            return false;
                        }
                    }
                }
                TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenGm2UbBegin, tok, 0u, 0u);
                uint32_t num_routed = 0u;
                if (is_preloaded) {
                    num_routed = static_cast<uint32_t>(asc_popc(valid_routed));
                    if constexpr (kHasSharedExperts) {
                        copy_gm_to_ub(ub_half[0].ptr() + num_routed * kHalfH,
                                      shared_output + static_cast<uint64_t>(tok) * kConfig.hidden,
                                      1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    }
                    notify<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                    if constexpr (kHasSharedExperts) {
                        copy_gm_to_ub(ub_half[1].ptr() + num_routed * kHalfH,
                                      shared_output + static_cast<uint64_t>(tok) * kConfig.hidden + kHalfH,
                                      1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    }
                    notify<PIPE_MTE2, PIPE_V>(kReduceFull, 1);
                } else {
                    for (uint32_t hs = 0u; hs < 2u; ++hs) {
                        const uint32_t ch_off = hs * kHalfH;
                        wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, hs);
                        const auto dst_ub = ub_half[hs].ptr();
                        uint32_t nr = 0u;
                        if (valid_routed == kRoutedMask64) {
                            copy_gm_to_ub(dst_ub, combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden + ch_off,
                                          kConfig.num_topk, kHalfH, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            nr = kConfig.num_topk;
                        } else {
                            for (uint64_t m = valid_routed; m != 0; m &= m - 1ull) {
                                const uint32_t topk_slot_idx = static_cast<uint32_t>(asc_ffz(~m));
                                copy_gm_to_ub(dst_ub + nr * kHalfH,
                                              combine_in + kConfig.get_combine_m_idx(topk_slot_idx, tok) * kConfig.hidden + ch_off,
                                              1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                ++nr;
                            }
                        }
                        if constexpr (kHasSharedExperts) {
                            copy_gm_to_ub(dst_ub + nr * kHalfH,
                                          shared_output + static_cast<uint64_t>(tok) * kConfig.hidden + ch_off,
                                          1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        }
                        notify<PIPE_MTE2, PIPE_V>(kReduceFull, hs);
                        if (hs == 0u) {
                            num_routed = nr;
                        }
                    }
                }
                TL_S4_PROF_SYNC_MTE2(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenGm2UbEnd, tok, num_routed, 0u);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenVecRmsBegin, tok, 0u, 0u);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                vf_combine_reduce_rms_sentinel_f32_half<kHasSharedExperts, kCheck512BOnly, false>(
                    ub_half[0].ptr(), ub_sum0.ptr(), num_routed, kHalfH, ub_sq_fast.ptr(), ub_sentinel_status.ptr(), 0u);
                notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                wait<PIPE_MTE2, PIPE_V>(kReduceFull, 1);
                vf_combine_reduce_rms_sentinel_f32_half<kHasSharedExperts, kCheck512BOnly, true>(
                    ub_half[1].ptr(), ub_sum0.ptr() + kHalfH, num_routed, kHalfH, ub_sq_fast.ptr(), ub_sentinel_status.ptr(), 1u);
                notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 1);
                notify<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                wait<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                const auto st_ptr = reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status.ptr());
                if (st_ptr[0] == kCombineSentinelBF16 || st_ptr[1] == kCombineSentinelBF16) {
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenVecRmsEnd, tok, 1u, 0u);
                    return false;
                }
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvCombineRecvTokenStart,
                              tok, 0u, static_cast<uint32_t>(valid_routed));
                const uint32_t os = reduce.out_stage;
                reduce.out_stage = os ^ 1u;
                wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty, os);
                vf_rms_norm_f32<kConfig.hidden>(ub_sum0.ptr(), ub_weight_f32.ptr(), ub_out_fast[os].ptr(), rms_eps, ub_sq_fast.ptr());
                notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, os);
                TL_S4_PROF_SYNC_V(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenVecRmsEnd, tok, 0u, 0u);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenUb2GmBegin, tok, os, 0u);
                wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, os);
                copy_ub_to_gm(output + static_cast<uint64_t>(tok) * kConfig.hidden,
                              ub_out_fast[os].ptr(), 1, kConfig.hidden, kRowBytes,
                              asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty, os);
                TL_S4_PROF_SYNC_MTE3(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedTokenUb2GmEnd, tok, os, 0u);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvCombineRecvTokenDone,
                              tok, 0u, static_cast<uint32_t>(valid_routed));
                return true;
            };

            if (is_aiv0_static) {
                if (use_hybrid_sharded) {
                    pre_tok[1] = ~uint32_t{0};
                }
                const uint32_t n_pre_slots = use_hybrid_sharded ? 1u : 2u;
                for (uint32_t s = 0; s < n_pre_slots; ++s) {
                    if (pre_tok[s] < num_tokens) {
                        pre_target_mask |= (1u << s);
                        uint64_t vr = 0ull;
                        uint64_t meta64 = 0ull;
                        for (uint32_t k = 0; k < kConfig.num_topk; ++k) {
                            const uint32_t tk = pre_tok[s] * kConfig.num_topk + k;
                            if (k == 0 || (tk & 1u) == 0) {
                                meta64 = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, tk & ~1u));
                            }
                            const uint32_t dm = static_cast<uint32_t>(meta64 >> (32u * (tk & 1u)));
                            if (dm != ~uint32_t{0}) {
                                vr |= 1ull << k;
                            }
                        }
                        pre_valid_routed[s] = vr;
                    }
                }
            }

            uint32_t idle_backoff = 16u;
            wait_until([&]() __aicore__ {
                const bool epilogue_done = poll_epilogue();
                if (!use_steal && !use_hybrid_sharded && reduce.num_remaining_tokens == 0) {
                    if (epilogue_done) {
                        TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                        return true;
                    }
                    TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitDrainBegin, 1u, aiv_idx, 0u);
                    backoff(idle_backoff);
                    idle_backoff = s4_min(idle_backoff * 2u, 64u);
                    return false;
                }
                if (!reduce.shared_output_ready) {
                    reduce.shared_output_ready = is_block_ready(buffer, kLinear2Ready, 0, num_shared_ready_cores) ? 1u : 0u;
                    if (!reduce.shared_output_ready) {
                        if (is_aiv0_static) {
                            if (use_hybrid_sharded && (pre_done_mask == 1u) && (pre_tok[1] == ~uint32_t{0})) {
                                const uint32_t lim = hybrid_shard_limit(hybrid_my_shard);
                                auto* ctr = hybrid_shard_ctr(hybrid_my_shard);
                                if (asc_load_dev(ctr) < lim) {
                                    const uint32_t idx = asc_atomic_add(ctr, 1u);
                                    if (idx < lim) {
                                        const uint32_t tok1 = kNumAIVs + hybrid_my_shard + idx * kNumHybridShards;
                                        pre_tok[1] = tok1;
                                        uint64_t vr1 = 0ull;
                                        uint64_t meta64 = 0ull;
                                        for (uint32_t k = 0; k < kConfig.num_topk; ++k) {
                                            const uint32_t tk = tok1 * kConfig.num_topk + k;
                                            if (k == 0 || (tk & 1u) == 0) {
                                                meta64 = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, tk & ~1u));
                                            }
                                            if (static_cast<uint32_t>(meta64 >> (32u * (tk & 1u))) != ~uint32_t{0}) {
                                                vr1 |= 1ull << k;
                                            }
                                        }
                                        pre_valid_routed[1] = vr1;
                                        pre_target_mask |= 2u;
                                        pre_claimed_mask |= 2u;
                                    }
                                }
                            }
                            const uint32_t rem_pre = pre_target_mask & ~(pre_done_mask | pre_skip_mask);
                            if (rem_pre != 0u) {
                                uint32_t s = probe_slot;
                                if (((rem_pre >> s) & 1u) == 0u) {
                                    s ^= 1u;
                                }
                                probe_slot = s ^ 1u;
                                const uint32_t tok = pre_tok[s];
                                const uint64_t vr = pre_valid_routed[s];
                                const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                                    combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden + kConfig.hidden) - kDataBlockBytes;
                                asc_copy_gm2ub_align(
                                    ub_probe_fast, tail_src, kConfig.num_topk, kDataBlockBytes, 0, 0, false,
                                    asc_load_l2_cache_mode::NOTALLOC_KEEP, kRouteStrideBytes, kDataBlockBytes);
                                notify<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                                wait<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                                constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                                const auto probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_probe_fast);
                                bool all_arrived = true;
                                for (uint64_t m = vr; m != 0; m &= m - 1ull) {
                                    const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                                    if (probe_u64[k * kU64PerBlock + (kU64PerBlock - 1u)] == kCombineSentinelU64) {
                                        all_arrived = false;
                                        break;
                                    }
                                }
                                if (all_arrived) {
                                    bool can_prereduce = true;
                                    if (use_steal && s == 1u && (((pre_claimed_mask >> 1u) & 1u) == 0u)) {
                                        if (asc_load_dev(core_steal_ctr) == 0u && asc_atomic_add(core_steal_ctr, 1u) == 0u) {
                                            pre_claimed_mask |= 2u;
                                        } else {
                                            pre_skip_mask |= 2u;
                                            can_prereduce = false;
                                        }
                                    }
                                    if (can_prereduce) {
                                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedPrereduceBegin, tok, s, 0u);
                                        uint32_t num_routed = 0u;
                                        for (uint32_t hs = 0; hs < 2u; ++hs) {
                                            const uint32_t ch_off = hs * kHalfH;
                                            wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, hs);
                                            const auto ub_in = ub_half[hs].ptr();
                                            uint32_t nr = 0u;
                                            if (vr == kRoutedMask64) {
                                                copy_gm_to_ub(ub_in, combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden + ch_off,
                                                              kConfig.num_topk, kHalfH, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                                nr = kConfig.num_topk;
                                            } else {
                                                for (uint64_t m = vr; m != 0; m &= m - 1ull) {
                                                    const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                                                    copy_gm_to_ub(ub_in + nr * kHalfH,
                                                                  combine_in + kConfig.get_combine_m_idx(k, tok) * kConfig.hidden + ch_off,
                                                                  1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                                    ++nr;
                                                }
                                            }
                                            notify<PIPE_MTE2, PIPE_V>(kReduceFull, hs);
                                            if (hs == 0u) {
                                                num_routed = nr;
                                            }
                                        }
                                        __ubuf__ float* dst_sum = (s == 0u) ? ub_sum0.ptr() : ub_sum1.ptr();
                                        wait<PIPE_MTE2, PIPE_V>(kReduceFull, 0);
                                        vf_combine_reduce_routed_only_sentinel_f32_half<kCheck512BOnly>(
                                            ub_half[0].ptr(), dst_sum, num_routed, kHalfH, ub_sentinel_status.ptr(), 0u);
                                        notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                                        wait<PIPE_MTE2, PIPE_V>(kReduceFull, 1);
                                        vf_combine_reduce_routed_only_sentinel_f32_half<kCheck512BOnly>(
                                            ub_half[1].ptr(), dst_sum + kHalfH, num_routed, kHalfH, ub_sentinel_status.ptr(), 1u);
                                        notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 1);
                                        notify<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                                        wait<PIPE_V, PIPE_S>(kSentinelChecked, 0);
                                        const auto st_ptr = reinterpret_cast<__ubuf__ volatile uint16_t*>(ub_sentinel_status.ptr());
                                        if (st_ptr[0] != kCombineSentinelBF16 && st_ptr[1] != kCombineSentinelBF16) {
                                            pre_done_mask |= (1u << s);
                                        }
                                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedPrereduceEnd, tok, s, (pre_done_mask >> s) & 1u);
                                        idle_backoff = 16u;
                                        return false;
                                    }
                                }
                            }
                        } else if (epilogue_done && !reduce.routed_preloaded) {
                            const uint32_t tok = reduce.token_idx;
                            const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                                combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden + kConfig.hidden) - kDataBlockBytes;
                            asc_copy_gm2ub_align(
                                ub_probe_fast, tail_src, kConfig.num_topk, kDataBlockBytes, 0, 0, false,
                                asc_load_l2_cache_mode::NOTALLOC_KEEP, kRouteStrideBytes, kDataBlockBytes);
                            notify<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                            uint64_t valid_routed = 0ull;
                            uint64_t meta64 = 0ull;
                            for (uint32_t k = 0; k < kConfig.num_topk; ++k) {
                                const uint32_t tk = tok * kConfig.num_topk + k;
                                if (k == 0 || (tk & 1u) == 0) {
                                    meta64 = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, tk & ~1u));
                                }
                                if (static_cast<uint32_t>(meta64 >> (32u * (tk & 1u))) != ~uint32_t{0}) {
                                    valid_routed |= 1ull << k;
                                }
                            }
                            wait<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                            constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                            const auto probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_probe_fast);
                            bool all_arrived = true;
                            for (uint64_t m = valid_routed; m != 0; m &= m - 1ull) {
                                const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                                if (probe_u64[k * kU64PerBlock + (kU64PerBlock - 1u)] == kCombineSentinelU64) {
                                    all_arrived = false;
                                    break;
                                }
                            }
                            if (all_arrived) {
                                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedPreloadRoutedBegin, tok, 0u, 0u);
                                for (uint32_t hs = 0; hs < 2u; ++hs) {
                                    const uint32_t ch_off = hs * kHalfH;
                                    wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, hs);
                                    const auto ub_in = ub_half[hs].ptr();
                                    if (valid_routed == kRoutedMask64) {
                                        copy_gm_to_ub(ub_in, combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden + ch_off,
                                                      kConfig.num_topk, kHalfH, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                    } else {
                                        uint32_t dst_r = 0;
                                        for (uint64_t m = valid_routed; m != 0; m &= m - 1ull) {
                                            const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                                            copy_gm_to_ub(ub_in + dst_r * kHalfH,
                                                          combine_in + kConfig.get_combine_m_idx(k, tok) * kConfig.hidden + ch_off,
                                                          1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                            ++dst_r;
                                        }
                                    }
                                }
                                reduce.active_routed_mask = valid_routed;
                                reduce.routed_preloaded = 1;
                                TL_S4_PROF_SYNC_MTE2(prof_raw);
                                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvRedPreloadRoutedEnd, tok, 0u, 0u);
                            }
                        }
                        TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitSharedBegin, 1u, aiv_idx, epilogue_done ? 1u : 0u);
                        backoff(idle_backoff);
                        idle_backoff = s4_min(idle_backoff * 2u, epilogue_done ? 64u : 32u);
                        return false;
                    }
                    TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                    idle_backoff = 16u;
                }

                if (is_aiv0_static && pre_done_mask != 0u) {
                    uint32_t fin_slots[2]{0u, 0u};
                    uint32_t n_fin = 0u;
                    if (pre_done_mask & 1u) {
                        fin_slots[n_fin++] = 0u;
                    }
                    if (pre_done_mask & 2u) {
                        fin_slots[n_fin++] = 1u;
                    }
                    for (uint32_t p = 0; p < n_fin; ++p) {
                        const uint32_t tok = pre_tok[fin_slots[p]];
                        wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, p);
                        copy_gm_to_ub(ub_half[p].ptr(),
                                      shared_output + static_cast<uint64_t>(tok) * kConfig.hidden,
                                      1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        notify<PIPE_MTE2, PIPE_V>(kReduceFull, p);
                    }
                    for (uint32_t p = 0; p < n_fin; ++p) {
                        const uint32_t s = fin_slots[p];
                        const uint32_t tok = pre_tok[s];
                        const uint32_t os = reduce.out_stage;
                        reduce.out_stage = os ^ 1u;
                        wait<PIPE_MTE2, PIPE_V>(kReduceFull, p);
                        wait<PIPE_MTE3, PIPE_V>(kOutputRowEmpty, os);
                        vf_finalize_shared_and_rms_norm_f32<kConfig.hidden>(
                            (s == 0u) ? ub_sum0.ptr() : ub_sum1.ptr(),
                            ub_half[p].ptr(),
                            ub_weight_f32.ptr(),
                            ub_out_fast[os].ptr(),
                            rms_eps,
                            ub_sq_fast.ptr());
                        notify<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, p);
                        notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, os);
                        wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, os);
                        copy_ub_to_gm(output + static_cast<uint64_t>(tok) * kConfig.hidden,
                                      ub_out_fast[os].ptr(), 1, kConfig.hidden, kRowBytes,
                                      asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
                        notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty, os);
                        reduce.reduced_token_mask[0] |= (1u << s);
                        --reduce.num_remaining_tokens;
                    }
                    if (pre_done_mask & 1u) {
                        own_done = 1u;
                    }
                    if (pre_done_mask & 2u) {
                        tail_done = 1u;
                    }
                    pre_claimed_mask &= ~pre_done_mask;
                    pre_done_mask = 0u;
                    idle_backoff = 16u;
                    if (!use_steal && !use_hybrid_sharded && reduce.num_remaining_tokens == 0) {
                        return epilogue_done;
                    }
                    return false;
                }

                if (use_hybrid_sharded) {
                    if (is_aiv0_static && (pre_claimed_mask & 2u)) {
                        hybrid_active_tok = pre_tok[1];
                        pre_claimed_mask &= ~2u;
                    }
                    bool made_progress = false;
                    if (!own_done) {
                        const uint32_t my_tok = aiv_idx;
                        const bool is_pre = (!is_aiv0_static && reduce.routed_preloaded != 0u);
                        if (is_pre) {
                            reduce.routed_preloaded = 0u;
                        }
                        if (probe_and_reduce_one(my_tok, is_pre, reduce.active_routed_mask)) {
                            own_done = 1u;
                            made_progress = true;
                        }
                    }
                    if (own_done) {
                        if (hybrid_active_tok != ~uint32_t{0}) {
                            if (probe_and_reduce_one(hybrid_active_tok, false, 0ull)) {
                                hybrid_active_tok = ~uint32_t{0};
                                made_progress = true;
                            }
                        }
                        while (hybrid_active_tok == ~uint32_t{0} && hybrid_shard_off < kNumHybridShards) {
                            const uint32_t sh = (hybrid_my_shard + hybrid_shard_off) & (kNumHybridShards - 1u);
                            const uint32_t lim = hybrid_shard_limit(sh);
                            auto* ctr = hybrid_shard_ctr(sh);
                            if (asc_load_dev(ctr) >= lim) {
                                ++hybrid_shard_off;
                                continue;
                            }
                            const uint32_t idx = asc_atomic_add(ctr, 1u);
                            if (idx >= lim) {
                                ++hybrid_shard_off;
                                continue;
                            }
                            const uint32_t tok = kNumAIVs + sh + idx * kNumHybridShards;
                            if (probe_and_reduce_one(tok, false, 0ull)) {
                                made_progress = true;
                            } else {
                                hybrid_active_tok = tok;
                            }
                        }
                    }
                    if (own_done && hybrid_active_tok == ~uint32_t{0} && hybrid_shard_off >= kNumHybridShards) {
                        if (epilogue_done) {
                            TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                            return true;
                        }
                        TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitDrainBegin, 1u, aiv_idx, 0u);
                        backoff(idle_backoff);
                        idle_backoff = s4_min(idle_backoff * 2u, 64u);
                        return false;
                    }
                    if (made_progress) {
                        idle_backoff = 16u;
                        return false;
                    }
                    TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitRoutedBegin, 1u, aiv_idx,
                                        (own_done ? 0u : 1u) + ((hybrid_active_tok != ~uint32_t{0}) ? 1u : 0u));
                    backoff(idle_backoff);
                    idle_backoff = s4_min(idle_backoff * 2u, 32u);
                    return false;
                }

                if (use_steal) {
                    if (is_aiv0_static && (pre_claimed_mask & 2u)) {
                        if (probe_and_reduce_one(pre_tok[1], false, 0ull)) {
                            pre_claimed_mask = 0u;
                            tail_done = 1u;
                            idle_backoff = 16u;
                            return false;
                        }
                        TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitRoutedBegin, 1u, aiv_idx, 2u);
                        backoff(idle_backoff);
                        idle_backoff = s4_min(idle_backoff * 2u, 32u);
                        return false;
                    }
                    bool made_progress = false;
                    if (!own_done) {
                        const uint32_t my_tok = aiv_idx;
                        const bool is_pre = (!is_aiv0_static && reduce.routed_preloaded != 0u);
                        if (is_pre) {
                            reduce.routed_preloaded = 0u;
                        }
                        if (probe_and_reduce_one(my_tok, is_pre, reduce.active_routed_mask)) {
                            own_done = 1u;
                            made_progress = true;
                        }
                    }
                    if (!tail_done) {
                        if (!tail_owned) {
                            if (asc_load_dev(core_steal_ctr) != 0u) {
                                tail_done = 1u;
                            } else if (own_done) {
                                if (asc_atomic_add(core_steal_ctr, 1u) == 0u) {
                                    tail_owned = 1u;
                                } else {
                                    tail_done = 1u;
                                }
                            } else if (is_aiv0_static) {
                                // AIV0's own tok=c is not ready yet: check if shared_tail_tok (c+64) is ready out-of-order!
                                const auto tail_src = reinterpret_cast<__gm__ uint8_t*>(
                                    combine_in + kConfig.get_combine_m_idx(0, shared_tail_tok) * kConfig.hidden + kConfig.hidden) - kDataBlockBytes;
                                asc_copy_gm2ub_align(
                                    ub_probe_fast, tail_src, kConfig.num_topk, kDataBlockBytes, 0, 0, false,
                                    asc_load_l2_cache_mode::NOTALLOC_KEEP, kRouteStrideBytes, kDataBlockBytes);
                                notify<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                                wait<PIPE_MTE2, PIPE_S>(kTailProbeFull);
                                constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                                const auto probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(ub_probe_fast);
                                bool tail_ready = true;
                                for (uint64_t m = pre_valid_routed[1]; m != 0; m &= m - 1ull) {
                                    const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                                    if (probe_u64[k * kU64PerBlock + (kU64PerBlock - 1u)] == kCombineSentinelU64) {
                                        tail_ready = false;
                                        break;
                                    }
                                }
                                if (tail_ready) {
                                    if (asc_atomic_add(core_steal_ctr, 1u) == 0u) {
                                        tail_owned = 1u;
                                    } else {
                                        tail_done = 1u;
                                    }
                                }
                            }
                        }
                        if (tail_owned) {
                            if (probe_and_reduce_one(shared_tail_tok, false, 0ull)) {
                                tail_owned = 0u;
                                tail_done = 1u;
                                made_progress = true;
                            }
                        }
                    }
                    if (own_done && tail_done) {
                        if (epilogue_done) {
                            TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                            return true;
                        }
                        TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitDrainBegin, 1u, aiv_idx, 0u);
                        backoff(idle_backoff);
                        idle_backoff = s4_min(idle_backoff * 2u, 64u);
                        return false;
                    }
                    if (made_progress) {
                        idle_backoff = 16u;
                        return false;
                    }
                    TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitRoutedBegin, 1u, aiv_idx, (own_done ? 0u : 1u) + (tail_done ? 0u : 1u));
                    backoff(idle_backoff);
                    idle_backoff = s4_min(idle_backoff * 2u, 32u);
                    return false;
                }

                const uint32_t prev_rem = reduce.num_remaining_tokens;
                const bool reduce_done = advance_combine_reduce<true, kPreloadStages>(
                    buffer, output, num_tokens, active_bank, reduce, ub_reduce_inputs, rms_eps, rms_weight, ~0u,
                    &pending, ub_sentinel_status.ptr(), ub_token_meta.ptr(), ub_tail_probe.ptr(), nullptr, prof_raw);
                if (epilogue_done && reduce_done) {
                    TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                    return true;
                }
                if (reduce.num_remaining_tokens == prev_rem) {
                    TL_S4_PROF_WAIT_SET(buffer, prof_raw,
                                        reduce_done ? tl_mega_s4_prof::kEvRedWaitDrainBegin : tl_mega_s4_prof::kEvRedWaitRoutedBegin,
                                        1u, aiv_idx, reduce.num_remaining_tokens);
                    if (reduce.speculative == 0u) {
                        idle_backoff = 16u;
                    }
                    backoff(idle_backoff);
                    idle_backoff = s4_min(idle_backoff * 2u, 32u);
                } else {
                    TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                    idle_backoff = 16u;
                }
                return false;
            }, [&]() __aicore__ {
                if (!reduce.shared_output_ready) {
                    print_local_timeout(rank_idx);
                    return;
                }
                print_peer_timeout(rank_idx, aiv_idx, reduce.blocking_rank_idx, 0ull, false);
            });
        } else
#endif
        {
        uint32_t idle_backoff = 32u;
        wait_until([&]() __aicore__ {
            const bool epilogue_done = poll_epilogue();
            if (reduce.num_remaining_tokens == 0) {
                if (epilogue_done) {
                    TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                    return true;
                }
                TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitDrainBegin, 1u, aiv_idx, 0u);
                backoff(idle_backoff);
                idle_backoff = s4_min(idle_backoff * 2u, 256u);
                return false;
            }
            if constexpr (kHasSharedExperts) {
                if (!reduce.shared_output_ready) {
                    reduce.shared_output_ready = is_block_ready(buffer, kLinear2Ready, 0, num_shared_ready_cores) ? 1u : 0u;
                    if (!reduce.shared_output_ready) {
                        if constexpr (kCanFastRMSNormSentinel) {
                            if (!reduce.routed_preloaded) {
                                const uint32_t tok = reduce.token_idx;
                                const auto combine_in = kWs.combine_input.get_ptr(buffer, active_bank * kWs.combine_bank_elems);
                                uint64_t valid_routed = 0;
                                uint64_t meta64 = 0;
                                bool all_arrived = true;
                                for (uint32_t k = 0; k < kConfig.num_topk; ++k) {
                                    const uint32_t tk = tok * kConfig.num_topk + k;
                                    if (k == 0 || (tk & 1u) == 0) {
                                        meta64 = asc_load_dev(kWs.token_dst_metadata.get_ptr<uint64_t>(buffer, tk & ~1u));
                                    }
                                    const uint32_t dm = static_cast<uint32_t>(meta64 >> (32u * (tk & 1u)));
                                    if (dm != ~uint32_t{0}) {
                                        const auto rptr = combine_in + kConfig.get_combine_m_idx(k, tok) * kConfig.hidden;
                                        const auto tptr = reinterpret_cast<__gm__ uint64_t*>(rptr + kConfig.hidden) - 1;
                                        if (asc_load_dev(tptr) == kCombineSentinelU64) {
                                            all_arrived = false;
                                            break;
                                        }
                                        valid_routed |= 1ull << k;
                                    }
                                }
                                if (all_arrived) {
                                    constexpr uint64_t kRoutedMask64 = (1ull << kConfig.num_topk) - 1ull;
                                    constexpr uint64_t kRouteStrideBytes = static_cast<uint64_t>(kConfig.num_max_tokens_per_rank) * kRowBytes;
                                    if constexpr (kCanFastRMSNormSentinelHalfDB) {
                                        constexpr uint32_t kHalfH = kConfig.hidden / 2u;
                                        constexpr uint64_t kHalfBytes = static_cast<uint64_t>(kHalfH) * sizeof(bfloat16_t);
                                        constexpr ub_ptr<bfloat16_t> ub_half(kNumCombineInputs, kHalfH, kSentinelHeaderBytes);
                                        for (uint32_t hs = 0; hs < 2u; ++hs) {
                                            const uint32_t ch_off = hs * kHalfH;
                                            wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, hs);
                                            const auto ub_in = ub_half[hs].ptr();
                                            if (valid_routed == kRoutedMask64) {
                                                copy_gm_to_ub(ub_in, combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden + ch_off,
                                                              kConfig.num_topk, kHalfH, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                            } else {
                                                uint32_t dst_r = 0;
                                                for (uint64_t m = valid_routed; m != 0; m &= m - 1ull) {
                                                    const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                                                    copy_gm_to_ub(ub_in + dst_r * kHalfH,
                                                                  combine_in + kConfig.get_combine_m_idx(k, tok) * kConfig.hidden + ch_off,
                                                                  1, kHalfH, kHalfBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                                    ++dst_r;
                                                }
                                            }
                                        }
                                    } else {
                                        wait<PIPE_V, PIPE_MTE2>(kReduceInputsEmpty, 0);
                                        const auto ub_in = ub_reduce_inputs[0].ptr();
                                        if (valid_routed == kRoutedMask64) {
                                            copy_gm_to_ub(ub_in, combine_in + kConfig.get_combine_m_idx(0, tok) * kConfig.hidden,
                                                          kConfig.num_topk, kConfig.hidden, kRouteStrideBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                        } else {
                                            uint32_t dst_r = 0;
                                            for (uint64_t m = valid_routed; m != 0; m &= m - 1ull) {
                                                const uint32_t k = static_cast<uint32_t>(asc_ffz(~m));
                                                copy_gm_to_ub(ub_in + dst_r * kConfig.hidden,
                                                              combine_in + kConfig.get_combine_m_idx(k, tok) * kConfig.hidden,
                                                              1, kConfig.hidden, kRowBytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                                                ++dst_r;
                                            }
                                        }
                                    }
                                    reduce.active_routed_mask = valid_routed;
                                    reduce.routed_preloaded = 1;
                                }
                            }
                        }
                        TL_S4_PROF_WAIT_SET(buffer, prof_raw, tl_mega_s4_prof::kEvRedWaitSharedBegin, 1u, aiv_idx, epilogue_done ? 1u : 0u);
                        backoff(idle_backoff);
                        idle_backoff = s4_min(idle_backoff * 2u, 128u);
                        return false;
                    }
                    TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                    idle_backoff = 32u;
                }
            }
            const uint32_t prev_rem = reduce.num_remaining_tokens;
            const bool reduce_done = advance_combine_reduce<true, kPreloadStages>(
                buffer, output, num_tokens, active_bank, reduce, ub_reduce_inputs, rms_eps, rms_weight, ~0u,
                &pending, ub_sentinel_status.ptr(), ub_token_meta.ptr(), ub_tail_probe.ptr(), nullptr, prof_raw);
            if (epilogue_done && reduce_done) {
                TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                return true;
            }
            if (reduce.num_remaining_tokens == prev_rem) {
                TL_S4_PROF_WAIT_SET(buffer, prof_raw,
                                    reduce_done ? tl_mega_s4_prof::kEvRedWaitDrainBegin : tl_mega_s4_prof::kEvRedWaitRoutedBegin,
                                    1u, aiv_idx, reduce.num_remaining_tokens);
                backoff(idle_backoff);
                idle_backoff = s4_min(idle_backoff * 2u, 256u);
            } else {
                TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
                idle_backoff = 32u;
            }
            return false;
        }, [&]() __aicore__ {
            if (kHasSharedExperts && !reduce.shared_output_ready) {
                print_local_timeout(rank_idx);
                return;
            }
            print_peer_timeout(rank_idx, aiv_idx, reduce.blocking_rank_idx, 0ull, false);
        });
        }
    } else {
        struct PreloadSlot {
            uint32_t tok = ~uint32_t{0}, ch_idx = 0, ch_len = kConfig.hidden, valid = 0, pending = 0, meta[kConfig.num_topk]{};
        };
        PreloadSlot slots[kPreloadStages ? kPreloadStages : 1]{};
        uint32_t next_slot = 0u;
        wait_until([&]() __aicore__ {
            const uint32_t prev_rem = reduce.num_remaining_tokens;
            const bool reduce_done = advance_combine_reduce<true, kPreloadStages, kChannelSplit>(
                buffer, output, num_tokens, active_bank, reduce, ub_reduce_inputs, rms_eps, rms_weight, ~0u, slots,
                nullptr, nullptr, nullptr, &next_slot, prof_raw);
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
    uint32_t early_e0_done = 0;
};

__aicore__ inline void reset_cursor(ExpertCursor& c) {
    c.pool_block_end = 0;
    c.local_expert_idx = ~uint32_t{0};
    c.num_expert_tokens = 0;
    c.num_expert_m_blocks = 0;
}

__aicore__ inline void reset_reduce(CombineReduceState& r, uint32_t aiv_idx, uint32_t num_tokens) {
    r.aiv_idx = aiv_idx;
    r.token_idx = aiv_idx;
    r.channel_idx = 0;
    r.stage_idx = 0;
    r.out_stage = 0;
    r.speculative = 1;
    r.routed_preloaded = 0;
    if constexpr (kCanHalfTailNoRMS || kCanHalfTailSentinelNoRMS) {
        const uint32_t tail_start = (num_tokens / kNumAIVs) * kNumAIVs;
        const uint32_t tail_rem = num_tokens - tail_start;
        if (tail_start > 0u && tail_rem > 0u && tail_rem <= kNumAIVs / 2u) {
            r.num_remaining_tokens = (tail_start / kNumAIVs) + ((aiv_idx & (kNumAIVs / 2u - 1u)) < tail_rem ? 1u : 0u);
        } else {
            r.num_remaining_tokens = num_tokens > aiv_idx ? cdiv(num_tokens - aiv_idx, kNumAIVs) : 0;
        }
    } else {
        r.num_remaining_tokens = num_tokens > aiv_idx ? cdiv(num_tokens - aiv_idx, kNumAIVs) : 0;
    }
    r.shared_output_ready = 0;
    r.blocking_rank_idx = 0;
    r.active_routed_mask = 0;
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
    st.early_e0_done = 0;
    asc_set_mmad_direction_n();
}

__aicore__ inline int32_t aic_next_task(
    __gm__ uint8_t* buffer, int64_t* st_raw, uint32_t num_tokens, uint32_t core_idx, int32_t* out_meta, int64_t* prof_raw = nullptr) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<AicState*>(st_raw);
    const auto routed_m_block_count_ptr = kWs.routed_m_block_count.get_ptr(buffer);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? cdiv(num_tokens, BLOCK_M) : 0;
    const uint32_t reuse_shared_weights = num_shared_m_blocks > 1 ? 1u : 0u;

    if constexpr (kTraceOffset != 0) {
        if (st.schedule.task_base[0] == 0 && st.schedule.task_base[2] == 0 && st.metadata_ready == 0) {
            trace_stamp(buffer, core_idx, 4);
        }
    }

    while (true) {
        if constexpr (kOptEarlyE0) {
            if (st.metadata_ready == 2u && st.schedule.task_base[0] > 0u) {
                wait_until([&]() __aicore__ {
                    if (asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx)) == kMetadataComplete) {
                        return true;
                    }
                    backoff(16u);
                    return false;
                }, [&]() __aicore__ { print_local_timeout(core_idx); });
                asc_sync_data_barrier(DSB_DDR);
                st.num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & kCountValueMask;
                st.metadata_ready = 1u;
            }
        }
        BlockPhase block_phase;
        const uint32_t task_idx = take_linear_task(
            num_tokens, st.num_routed_m_blocks, st.schedule, core_idx, block_phase, st.metadata_ready != 0);
        if (block_phase == BlockPhase::kDone) {
            trace_stamp(buffer, core_idx, 7);
            out_meta[12] = static_cast<int32_t>(st.num_routed_m_blocks);
            return 0;
        }
        if (block_phase == BlockPhase::kNone) {
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicWaitMetaBegin, core_idx, 0u, 0u);
            wait_intra<PIPE_S, 0>(kMetadataFull);
            if constexpr (kOptEarlyE0) {
                if (early_e0_wave1_slot(core_idx, num_tokens) < kLocalN1BlksPerDomain && st.early_e0_done == 0u) {
                    st.early_e0_done = 1u;
                    asc_sync_data_barrier(DSB_DDR);
                    const uint32_t total_e0 =
                        asc_load_dev(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u)) & kCountValueMask;
                    const uint32_t num_e0_blks = kConfig.get_routed_m_blocks(total_e0);
                    if (num_e0_blks > 0u) {
                        st.num_routed_m_blocks = num_e0_blks;
                        st.metadata_ready = 2u;
                    } else {
                        wait_until([&]() __aicore__ {
                            if (asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx)) == kMetadataComplete) {
                                return true;
                            }
                            backoff(16u);
                            return false;
                        }, [&]() __aicore__ { print_local_timeout(core_idx); });
                        asc_sync_data_barrier(DSB_DDR);
                        st.num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & kCountValueMask;
                        st.metadata_ready = 1u;
                    }
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicWaitMetaEnd, core_idx, st.num_routed_m_blocks, 1u);
                    continue;
                }
            }
            st.num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & kCountValueMask;
            st.metadata_ready = 1;
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicWaitMetaEnd, core_idx, st.num_routed_m_blocks, 0u);
            continue;
        }

        const bool is_shared = (block_phase == BlockPhase::kSharedLinear1 || block_phase == BlockPhase::kSharedLinear2);
        const bool is_linear1 = (block_phase == BlockPhase::kLinear1 || block_phase == BlockPhase::kSharedLinear1);
        const uint32_t intermediate_hidden = is_shared ? kConfig.shared_intermediate_hidden : kConfig.intermediate_hidden;
        const uint32_t num_linear1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : kConfig.hidden / BLOCK_N;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? s4_min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M)
                                           : st.expert_cursors[layer_idx].advance_to(buffer, pool_block_idx);
        const bool sf_reuse = is_shared ? (reuse_shared_weights != 0)
                                        : (pool_block_idx + 1 < st.expert_cursors[layer_idx].pool_block_end);
        const uint32_t weight_block_idx = is_shared
            ? n_block_idx
            : st.expert_cursors[layer_idx].local_expert_idx * num_n_blocks + n_block_idx;
        const uint32_t input_block_idx = is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx);

        int32_t first_routed_handoff = 0;
        if (!is_shared && !st.routed_l1b_initialized) {
            first_routed_handoff = 1;
            st.routed_l1b_initialized = 1;
        } else if (is_shared && st.routed_l1b_initialized == 1) {
            first_routed_handoff = 2;
            st.routed_l1b_initialized = 2;
        }

        out_meta[0] = is_shared ? 1 : 0;
        out_meta[1] = is_linear1 ? 1 : 0;
        out_meta[2] = static_cast<int32_t>(valid_m);
        out_meta[3] = static_cast<int32_t>(pool_block_idx);
        out_meta[4] = static_cast<int32_t>(n_block_idx);
        out_meta[5] = static_cast<int32_t>(weight_block_idx);
        out_meta[6] = sf_reuse ? 1 : 0;
        out_meta[7] = static_cast<int32_t>(input_block_idx);
        out_meta[8] = first_routed_handoff;
        out_meta[9] = static_cast<int32_t>(num_shared_m_blocks);
        out_meta[10] = static_cast<int32_t>(num_linear1_n_blocks);
        out_meta[11] = static_cast<int32_t>(reuse_shared_weights);
        out_meta[12] = static_cast<int32_t>(st.num_routed_m_blocks);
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

template <uint32_t kMadK>
__aicore__ inline void aic_load_l0a_stage(
    __ca__ fp8_e4_t* l0a_base,
    uint32_t s_l0a,
    __cbuf__ fp8_e4_t* l1a_base,
    uint32_t s_l1,
    __cbuf__ uint16_t* l1_sfa_base,
    uint32_t s_sf,
    uint32_t m_fracs,
    uint32_t km,
    uint32_t sf_in,
    int32_t wait_sf,
    uint32_t ev_sf) {
    static_assert(kMadK == 128 || kMadK == 256, "Unsupported MAD_K");
    constexpr uint32_t kKFracs = kMadK / 32;
    constexpr uint32_t kSFPairs = kMadK / MX_SF_DIVISOR;
    __ca__ fp8_e4_t* l0a = l0a_base + static_cast<uint64_t>(s_l0a) * 32768;
    __cbuf__ fp8_e4_t* l1a = l1a_base + static_cast<uint64_t>(s_l1) * (BLOCK_M * BLOCK_K);
    __cbuf__ uint16_t* l1_sfa = l1_sfa_base + static_cast<uint64_t>(s_sf) * (BLOCK_M * 32);
    asc_copy_l12l0a(l0a, l1a, 0, km / 32, m_fracs, kKFracs, 16, m_fracs);
    if (wait_sf) {
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(ev_sf));
    }
    asc_copy_l12l0a_mx(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(l0a)) / 16,
        reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sfa),
        0,
        sf_in,
        m_fracs,
        kSFPairs,
        32,
        kSFPairs);
}

template <uint32_t kMadK>
__aicore__ inline void aic_load_l0b_and_mad_stage(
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
    uint32_t km,
    uint32_t sf_in,
    uint32_t am,
    uint32_t unit_flag,
    int32_t clear_accum) {
    static_assert(kMadK == 128 || kMadK == 256, "Unsupported MAD_K");
    constexpr uint32_t kKFracs = kMadK / 32;
    constexpr uint32_t kSFPairs = kMadK / MX_SF_DIVISOR;
    __ca__ fp8_e4_t* l0a = l0a_base + static_cast<uint64_t>(s_l0a) * 32768;
    __cb__ fp8_e4_t* l0b = l0b_base + static_cast<uint64_t>(s_l0b) * 32768;
    __cbuf__ fp8_e4_t* l1b = l1b_base + static_cast<uint64_t>(s_l1) * (BLOCK_N * BLOCK_K);
    __cbuf__ uint16_t* l1_sfb = l1_sfb_base + static_cast<uint64_t>(s_sf) * (BLOCK_N * 32);
    asc_copy_l12l0b(l0b, l1b, n0 / 16, km / 32, 8, kKFracs, 16, 8);
    asc_copy_l12l0b_mx(
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(l0b)) / 16,
        reinterpret_cast<__cbuf__ fp8_e8m0_t*>(l1_sfb),
        n0 / 16,
        sf_in,
        8,
        kSFPairs,
        32,
        kSFPairs);
    asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_l0b));
    asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(s_l0b));
    asc_mmad_mx(
        l0c,
        l0a,
        l0b,
        am,
        kMadK,
        128,
        static_cast<asc_unit_flag_mode>(unit_flag),
        true,
        false,
        clear_accum != 0);
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(s_l0b));
}

__aicore__ inline void aic_wait_input(
    __gm__ uint8_t* buffer,
    uint32_t rank_idx,
    int32_t is_shared,
    int32_t is_linear1,
    uint32_t num_shared_m_blocks,
    uint32_t pool_block_idx,
    uint32_t num_linear1_n_blocks) {
    const bool track_first = (kTraceOffset != 0) && (is_shared == 0) && (is_linear1 != 0) && (pool_block_idx == 0);
    if (track_first) {
        trace_stamp(buffer, static_cast<uint32_t>(block_idx), 5);
    }
    const uint32_t fw_blks = cdiv(kNumAICores, num_linear1_n_blocks);
    const uint32_t coop_blks =
        (kOptCoopDispBlks > 0u && kOptCoopDispBlks < fw_blks) ? kOptCoopDispBlks : fw_blks;
    const uint32_t disp_target =
        (kLowLatency && (kOptCoopDispAiv0 > 0u) && (is_shared == 0) && pool_block_idx < coop_blks)
            ? (kNumAICores + kOptCoopDispAiv0)
            : kNumAICores;
    wait_for_block(
        buffer,
        rank_idx,
        is_linear1 ? kDispatched : kLinear1Ready,
        (is_shared ? 0u : num_shared_m_blocks) + pool_block_idx,
        is_linear1 ? disp_target : num_linear1_n_blocks);
    if (track_first) {
        trace_stamp(buffer, static_cast<uint32_t>(block_idx), 6);
    }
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
    __ubuf__ bfloat16_t* dst,
    __cc__ float* src,
    uint32_t valid_m,
    uint32_t aligned_m) {
    asc_set_l0c_copy_nz_para(1, 0, 0);
    asc_copy_l0c2ub(
        dst,
        src + static_cast<uint64_t>(STORE_BLOCK_M) * FRAC_MN,
        128,
        valid_m,
        BLOCK_N,
        aligned_m,
        1,
        static_cast<asc_dual_dst_mode>(0),
        asc_unit_flag_mode::ENABLE_UPDATE,
        static_cast<asc_quant_mode>(16),
        asc_relu_pre_mode::NONE,
        false,
        true,
        false,
        false);
}

__aicore__ inline void aic_cleanup(
    __gm__ uint8_t* buffer, uint32_t core_idx, uint32_t num_tokens, uint32_t num_routed_m_blocks, int64_t* prof_raw = nullptr) {
    constexpr auto& kConfig = kWs.config;
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? cdiv(num_tokens, BLOCK_M) : 0;
    if constexpr (kHasSharedExperts) {
        asc_sync_data_barrier(DSB_DDR);
    }
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicCleanupWaitReadyBegin, core_idx, 0u, 0u);
    asc_sync_block_wait(PIPE_S, kCleanupReadyID);
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicCleanupWaitReadyEnd, core_idx, 0u, 0u);
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicCleanupInterSyncBegin, core_idx, 0u, 0u);
    asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
    asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicCleanupInterSyncEnd, core_idx, 0u, 0u);
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicCleanupZeroBegin, core_idx, 0u, 0u);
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
    const uint32_t num_steal_clear =
        (kSentinel && kOptReduceSteal) ? kNumAICores : ((kSentinel && kOptHybridShardedReduce) ? 8u : 0u);
    const uint32_t num_prefix_clear = (num_steal_clear > kConfig.num_ranks) ? num_steal_clear : kConfig.num_ranks;
    for (uint32_t peer_idx = core_idx; peer_idx < num_prefix_clear; peer_idx += kNumAICores) {
        asc_store_dev(kWs.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
    }
    if (core_idx == 0) {
        if constexpr (kOptStreamE0) {
            asc_store_dev(kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, kStreamE0CursorIdx), uint32_t{0});
            asc_store_dev(kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, kStreamE0DoneIdx), uint32_t{0});
        }
        asc_store_dev(kWs.routed_m_block_count.get_ptr(buffer), uint32_t{0});
        const uint64_t epoch = asc_load_dev(kWs.dispatch_epoch.get_ptr(buffer));
        const auto retired = kWs.retired.get_ptr(buffer);
        asc_store_dev(&retired->num_experts, uint64_t{kConfig.num_experts});
        asc_store_dev(&retired->metadata_end, kWs.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t));
        asc_store_dev(&retired->prev_tokens, uint64_t{kSentinel ? num_tokens : 0u});
        asc_store_dev(&retired->epoch, epoch);
    }
    asc_sync_data_barrier(DSB_DDR);
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAicCleanupZeroEnd, core_idx, 0u, 0u);
    trace_stamp(buffer, core_idx, 8);
}

// ===========================================================================
// 9. AIV0 Bridge Functions (Metadata + Weight Scheduler + Early/Final Reduce)
// ===========================================================================

struct Aiv0State {
    uint64_t active_bank = 0;
    uint32_t prev_tokens = 0;
    uint32_t num_routed_m_blocks = 0;
    uint32_t metadata_ready = 0;
    uint32_t early_e0_preloaded = 0;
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
    trace_stamp(buffer, core_idx, 0);
    // Exact 1:1 with mega_moe.hpp line 1250: compiler places ub_offsets in low UB safely below SIMT VF stack
    alignas(32) __ubuf__ int64_t ub_offsets[kConfig.num_ranks];
    copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets), reinterpret_cast<__gm__ uint8_t*>(offsets),
                  1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
    notify<PIPE_MTE2, PIPE_V>(kOffsetsFull);
    wait<PIPE_MTE2, PIPE_V>(kOffsetsFull);
    asc_vf_call<build_metadata_vf>(
        dim3(kNumDispatchThreads, 1, 1), buffer, num_tokens, rank_idx, core_idx, ub_offsets, cum_stats);

    auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
    const uint64_t current_epoch = kSentinel ? (asc_load_dev(&kWs.retired.get_ptr(buffer)->epoch) + 1ull) : 0ull;
    st.active_bank = kSentinel ? (current_epoch & 1ull) : 0ull;
    st.prev_tokens = kSentinel ? static_cast<uint32_t>(asc_load_dev(&kWs.retired.get_ptr(buffer)->prev_tokens)) : 0u;
    st.num_routed_m_blocks = 0;
    st.metadata_ready = 0;
    st.early_e0_preloaded = 0;
    st.schedule.task_base[0] = 0;
    st.schedule.task_base[1] = 0;
    st.schedule.task_base[2] = ~uint32_t{0};
    st.schedule.task_base[3] = ~uint32_t{0};
    reset_cursor(st.expert_cursors[0]);
    reset_cursor(st.expert_cursors[1]);
    reset_reduce(st.reduce, kCanAiv0StaticPreReduce ? core_idx : (2 * core_idx), num_tokens);

    if constexpr (kHasRMSNorm) {
        notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
    } else if constexpr (!kLowLatency) {
        notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
    }

    notify<PIPE_V, PIPE_S>(kMetadataDone);
    wait<PIPE_V, PIPE_S>(kMetadataDone);
    if constexpr (kSimMetaDelayCycles != 0) {
        backoff(kSimMetaDelayCycles);
    }
    if constexpr (kOptEarlyE0 || kOptW1Preload) {
        if (early_e0_wave1_slot(core_idx, num_tokens) < kLocalN1BlksPerDomain) {
            return 0;
        }
    }
    if constexpr (kLowLatency && (kOptCoopDispAiv0 > 0u) && !kOptEarlyE0 && !kOptW1Preload) {
        if (core_idx >= kNumAICores - kOptCoopDispAiv0) {
            return 0;
        }
    }
    const uint32_t num_routed_m_blocks = asc_load_dev(kWs.routed_m_block_count.get_ptr(buffer)) & kCountValueMask;
    st.num_routed_m_blocks = num_routed_m_blocks;
    st.metadata_ready = 1u;

    if constexpr (!kOptEarlyE0) {
        asc_store_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), kMetadataComplete);
    }
    notify_intra<PIPE_S, 0>(kMetadataFull);
    trace_stamp(buffer, core_idx, 1);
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
    if constexpr (kOptEarlyE0) {
        if (st.metadata_ready == 2u && st.schedule.task_base[0] > 0u) {
            wait_until([&]() __aicore__ {
                if (asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx)) == kMetadataComplete) {
                    return true;
                }
                backoff(16u);
                return false;
            }, [&]() __aicore__ { print_local_timeout(core_idx); });
            asc_sync_data_barrier(DSB_DDR);
            st.num_routed_m_blocks = asc_load_dev(kWs.routed_m_block_count.get_ptr(buffer)) & kCountValueMask;
            st.metadata_ready = 1u;
        }
        num_routed_m_blocks = st.num_routed_m_blocks;
    }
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

__simd_vf__ inline void vf_cast_fp4_to_fp8_scaled_64k_interleaved(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t kNumPackedBytesPerVector = sizeof(vector_int8_t) / 2;  // 128 B
    constexpr uint32_t kNumVectors = 8;
    constexpr uint32_t kNZVectorStride = 2;  // 256B-striped across 2 NZ stages to eliminate UB bank conflicts
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_int8_t shift_right, shift_left, fp8_mask;
    asc_duplicate_scalar(shift_right, static_cast<int8_t>(2));
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(shift_left), uint16_t{4});
    asc_duplicate_scalar(fp8_mask, static_cast<int8_t>(0x9c));

    auto src_ptr = reinterpret_cast<__ubuf__ int8_t*>(src);
    auto dst_ptr = dst;
    for (uint32_t packed_byte_idx = 0; packed_byte_idx < 32768; packed_byte_idx += kNumVectors * kNumPackedBytesPerVector) {
        vector_int8_t values[kNumVectors];
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            asc_loadalign_upsample_postupdate(values[vector_idx], src_ptr, kNumPackedBytesPerVector);
            asc_shiftleft(values[vector_idx], values[vector_idx], shift_left, mask);
            asc_shiftright(values[vector_idx], values[vector_idx], shift_right, mask);
            asc_and(values[vector_idx], values[vector_idx], fp8_mask, mask);
        }
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            asc_storealign_postupdate(
                dst_ptr, reinterpret_cast<vector_uint8_t&>(values[vector_idx]),
                kNZVectorStride * sizeof(vector_uint8_t), mask);
        }
    }
}

inline constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};

__aicore__ inline void aiv0_early_e0_prepare(
    __gm__ uint8_t* buffer,
    int64_t* st_raw,
    __gm__ const int8_t* w1_base,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    int32_t* st_stages) {
    if constexpr (!kOptEarlyE0) {
        (void)buffer; (void)st_raw; (void)w1_base; (void)num_tokens; (void)rank_idx; (void)core_idx; (void)st_stages;
        return;
    } else {
        constexpr auto& kConfig = kWs.config;
        const uint32_t w1_slot = early_e0_wave1_slot(core_idx, num_tokens);
        if (w1_slot >= kLocalN1BlksPerDomain) {
            return;
        }
        auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
        constexpr uint32_t kNZStripeBytes = 256u;
        constexpr uint32_t kPreloadK = (kConfig.hidden >= 4u * BLOCK_K) ? 4u : 0u;
        const uint32_t w_blk_e0 = (core_idx / kNumAICoresPerDomain) * kLocalN1BlksPerDomain + w1_slot;
        const auto* weight_data = reinterpret_cast<__gm__ const uint8_t*>(w1_base) +
                                  static_cast<uint64_t>(w_blk_e0) * BLOCK_N * (kConfig.hidden / 2u);
        if constexpr (kPreloadK == 4u) {
            #pragma unroll
            for (uint32_t kb = 0u; kb < 4u; ++kb) {
                auto* fp4_ptr = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kb) * 32768u);
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, kb);
                copy_gm_to_ub(fp4_ptr, const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(kb) * 32768u),
                              1, 32768u, 32768u, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, kb);
            }
            #pragma unroll
            for (uint32_t kb = 0u; kb < 2u; ++kb) {
                auto* fp4_ptr = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kb) * 32768u);
                auto* nz_ptr = reinterpret_cast<__ubuf__ uint8_t*>(131072u + static_cast<uintptr_t>(kb) * kNZStripeBytes);
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, kb);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, kb);
                vf_cast_fp4_to_fp8_scaled_64k_interleaved(fp4_ptr, nz_ptr);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, kb);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, kb);
            }
        }
        wait_until([&]() __aicore__ {
            if (asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, 0u)) != 0u) {
                return true;
            }
            backoff(16u);
            return false;
        }, [&]() __aicore__ { print_local_timeout(rank_idx); });
        asc_sync_data_barrier(DSB_DDR);
        const uint32_t total_e0 =
            asc_load_dev(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u)) & kCountValueMask;
        const uint32_t num_e0_blks = kConfig.get_routed_m_blocks(total_e0);
        notify_intra<PIPE_S, 0>(kMetadataFull);
        trace_stamp(buffer, core_idx, 1);
        if (num_e0_blks > 0u) {
            st.num_routed_m_blocks = num_e0_blks;
            st.metadata_ready = 2u;
            st.early_e0_preloaded = (kPreloadK == 4u) ? 1u : 0u;
            st_stages[3] = (kPreloadK == 4u) ? 1 : 0;
        } else {
            if constexpr (kPreloadK == 4u) {
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, 2u);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, 2u);
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, 3u);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, 3u);
                wait<PIPE_V, PIPE_MTE3>(kNZFull, 0u);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 0u);
                wait<PIPE_V, PIPE_MTE3>(kNZFull, 1u);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 1u);
            }
            wait_until([&]() __aicore__ {
                if (asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx)) == kMetadataComplete) {
                    return true;
                }
                backoff(16u);
                return false;
            }, [&]() __aicore__ { print_local_timeout(rank_idx); });
            asc_sync_data_barrier(DSB_DDR);
            st.num_routed_m_blocks = asc_load_dev(kWs.routed_m_block_count.get_ptr(buffer)) & kCountValueMask;
            st.metadata_ready = 1u;
            st.early_e0_preloaded = 0u;
            st_stages[3] = 0;
        }
    }
}

__aicore__ inline int32_t aiv0_w1_preload_wait(
    __gm__ uint8_t* buffer,
    int64_t* st_raw,
    __gm__ const int8_t* w1_base,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    int32_t* st_stages) {
    auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
    if constexpr (!kOptW1Preload) {
        (void)buffer; (void)w1_base; (void)num_tokens; (void)rank_idx; (void)core_idx; (void)st_stages;
        return static_cast<int32_t>(st.num_routed_m_blocks);
    } else {
        constexpr auto& kConfig = kWs.config;
        constexpr uint32_t kNumExpertsPerRank = kConfig.num_experts / kConfig.num_ranks;
        const uint32_t w1_slot = early_e0_wave1_slot(core_idx, num_tokens);
        if (w1_slot >= kLocalN1BlksPerDomain) {
            return static_cast<int32_t>(st.num_routed_m_blocks);
        }
        constexpr uint32_t kNZStripeBytes = 256u;
        constexpr uint32_t kPreloadK = (kConfig.hidden >= 4u * BLOCK_K) ? 4u : 0u;
        const uint32_t w_blk_e0 = (core_idx / kNumAICoresPerDomain) * kLocalN1BlksPerDomain + w1_slot;
        const auto* weight_data = reinterpret_cast<__gm__ const uint8_t*>(w1_base) +
                                  static_cast<uint64_t>(w_blk_e0) * BLOCK_N * (kConfig.hidden / 2u);
        if constexpr (kPreloadK == 4u) {
            #pragma unroll
            for (uint32_t kb = 0u; kb < 4u; ++kb) {
                auto* fp4_ptr = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kb) * 32768u);
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, kb);
                copy_gm_to_ub(fp4_ptr, const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(kb) * 32768u),
                              1, 32768u, 32768u, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, kb);
            }
            #pragma unroll
            for (uint32_t kb = 0u; kb < 2u; ++kb) {
                auto* fp4_ptr = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kb) * 32768u);
                auto* nz_ptr = reinterpret_cast<__ubuf__ uint8_t*>(131072u + static_cast<uintptr_t>(kb) * kNZStripeBytes);
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, kb);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, kb);
                vf_cast_fp4_to_fp8_scaled_64k_interleaved(fp4_ptr, nz_ptr);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, kb);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, kb);
            }
        }
        constexpr uint32_t kExpectedMetaArrivals = s4_min(kNumExpertsPerRank, kNumNonE0Wave1Cores);
        const auto routed_ptr = kWs.routed_m_block_count.get_ptr(buffer);
        uint32_t packed = 0u;
        wait_until([&]() __aicore__ {
            packed = asc_load_dev(routed_ptr);
            if ((packed & ~kCountValueMask) == kExpectedMetaArrivals * kCountArrivalBit) {
                return true;
            }
            backoff(16u);
            return false;
        }, [&]() __aicore__ { print_local_timeout(rank_idx); });
        asc_sync_data_barrier(DSB_DDR);
        const uint32_t num_routed_m_blocks = packed & kCountValueMask;
        st.num_routed_m_blocks = num_routed_m_blocks;
        st.metadata_ready = 1u;
        asc_store_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), kMetadataComplete);
        notify_intra<PIPE_S, 0>(kMetadataFull);
        trace_stamp(buffer, core_idx, 1);

        const uint32_t total_e0 =
            asc_load_dev(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u)) & kCountValueMask;
        if (total_e0 > 0u) {
            st.early_e0_preloaded = (kPreloadK == 4u) ? 1u : 0u;
            st_stages[3] = (kPreloadK == 4u) ? 1 : 0;
        } else {
            if constexpr (kPreloadK == 4u) {
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, 2u);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, 2u);
                wait<PIPE_MTE2, PIPE_V>(kFP4Full, 3u);
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, 3u);
                wait<PIPE_V, PIPE_MTE3>(kNZFull, 0u);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 0u);
                wait<PIPE_V, PIPE_MTE3>(kNZFull, 1u);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 1u);
            }
            st.early_e0_preloaded = 0u;
            st_stages[3] = 0;
        }
        return static_cast<int32_t>(num_routed_m_blocks);
    }
}

__aicore__ inline int32_t aiv0_coop_disp_prepare(
    __gm__ uint8_t* buffer,
    __gm__ int64_t* offsets,
    int64_t* st_raw,
    __gm__ const int8_t* w1_base,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    int32_t* st_stages,
    int64_t urma_channels_addr = 0,
    int64_t* prof_raw = nullptr) {
    auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
    if constexpr (!(kLowLatency && (kOptCoopDispAiv0 > 0u) && !kOptEarlyE0 && !kOptW1Preload)) {
        (void)buffer; (void)offsets; (void)w1_base; (void)num_tokens; (void)rank_idx; (void)core_idx;
        (void)st_stages; (void)urma_channels_addr; (void)prof_raw;
        return static_cast<int32_t>(st.num_routed_m_blocks);
    } else {
        if (core_idx < kNumAICores - kOptCoopDispAiv0) {
            return static_cast<int32_t>(st.num_routed_m_blocks);
        }
        constexpr auto& kConfig = kWs.config;
        constexpr uint32_t kNumFirstWaveBlocks = cdiv(kNumAICores, kConfig.get_num_linear1_n_blocks());
        constexpr uint32_t kCoopBlocks =
            (kOptCoopDispBlks > 0u && kOptCoopDispBlks < kNumFirstWaveBlocks)
                ? kOptCoopDispBlks
                : kNumFirstWaveBlocks;
        constexpr uint32_t kRowStride = kNumAICores + kOptCoopDispAiv0;
        constexpr uint32_t kAiv0DispStages = 2u;
        constexpr uint32_t sf_bytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
        constexpr uintptr_t kAiv0DispTokBase = 196608u;
#if TL_S4_DISPATCH_URMA
        constexpr uint32_t kAiv0DispRowBytes = kWs.dispatch_row_bytes;
        constexpr uint32_t kAiv0DispStageBytes = kAiv0DispRowBytes;
        constexpr uint32_t kAiv0DispChunkBytes = Workspace::kDispatchSentinelChunkBytes;
        constexpr uint32_t kAiv0DispNumChunks = kAiv0DispRowBytes / kAiv0DispChunkBytes;
        constexpr uint32_t kAiv0DispNumBanks = Workspace::kDispatchNumBanks;
        static_assert(kAiv0DispStageBytes >= kConfig.hidden + sf_bytes, "AIV0 coop disp URMA row too small");
#else
        constexpr uint32_t kAiv0DispStageBytes = aligned(kConfig.hidden + sf_bytes, uint32_t{kDataBlockBytes});
#endif
        constexpr uintptr_t kAiv0DispOffsetsAddr =
            aligned(kAiv0DispTokBase + kAiv0DispStages * kAiv0DispStageBytes, uintptr_t{64});
        constexpr uintptr_t kAiv0DispPeerTblAddr =
            aligned(kAiv0DispOffsetsAddr + kConfig.num_ranks * sizeof(int64_t), uintptr_t{64});
        static_assert(kAiv0DispPeerTblAddr + kConfig.num_ranks * sizeof(uint64_t) <= UBSizeBytes,
                      "AIV0 coop disp high-UB overflow");

        auto* ub_offsets = reinterpret_cast<__ubuf__ int64_t*>(kAiv0DispOffsetsAddr);
        copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_offsets), reinterpret_cast<__gm__ uint8_t*>(offsets),
                      1u, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t),
                      asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
#if TL_S4_DISPATCH_URMA
        const uint64_t current_epoch = kSentinel ? (asc_load_dev(&kWs.retired.get_ptr(buffer)->epoch) + 1ull) : 0ull;
        const uint32_t disp_bank = static_cast<uint32_t>(current_epoch % kAiv0DispNumBanks);
        uint64_t urma_peer_mask = 0ull;
        auto* peer_tbl_ub = reinterpret_cast<__ubuf__ uint64_t*>(kAiv0DispPeerTblAddr);
        if (urma_channels_addr != 0) {
            const auto lane = urma::combine_lane(core_idx, rank_idx, kConfig.num_ranks);
            const auto peer_tbl_gm = reinterpret_cast<__gm__ uint64_t*>(static_cast<uint64_t>(urma_channels_addr)) +
                                     urma::combine_lane_table_offset(lane, kNumAICores, kConfig.num_ranks) +
                                     kNumAICores;
            copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(peer_tbl_ub),
                          reinterpret_cast<__gm__ uint8_t*>(peer_tbl_gm),
                          1u, kConfig.num_ranks * sizeof(uint64_t), kConfig.num_ranks * sizeof(uint64_t),
                          asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        }
        notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
        wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
        if (urma_channels_addr != 0) {
            for (uint32_t p = 0u; p < kConfig.num_ranks; ++p) {
                if (peer_tbl_ub[p] != 0ull) {
                    urma_peer_mask |= (uint64_t{1} << p);
                }
            }
        }
#else
        (void)urma_channels_addr;
        notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
        wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
#endif

        // Optional Coop FP4-only W1 preload into lower UB [0..128K) during the ~16 us wait for e=0 prefix.
        bool did_fp4_preload = false;
        if constexpr (kOptCoopW1Preload && kConfig.hidden >= 4u * BLOCK_K) {
            const uint32_t w1_slot = early_e0_wave1_slot(core_idx, num_tokens);
            if (w1_slot < kLocalN1BlksPerDomain) {
                const uint32_t w_blk_e0 = (core_idx / kNumAICoresPerDomain) * kLocalN1BlksPerDomain + w1_slot;
                const auto* weight_data = reinterpret_cast<__gm__ const uint8_t*>(w1_base) +
                                          static_cast<uint64_t>(w_blk_e0) * BLOCK_N * (kConfig.hidden / 2u);
                #pragma unroll
                for (uint32_t kb = 0u; kb < 4u; ++kb) {
                    auto* fp4_ptr = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kb) * 32768u);
                    wait<PIPE_V, PIPE_MTE2>(kFP4Empty, kb);
                    copy_gm_to_ub(fp4_ptr, const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(kb) * 32768u),
                                  1u, 32768u, 32768u, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    notify<PIPE_MTE2, PIPE_V>(kFP4Full, kb);
                }
                did_fp4_preload = true;
            }
        }

        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kAiv0DispFull{0};
        constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kAiv0DispEmpty{0};
        const uint32_t disp_id = kNumAICores + (core_idx - (kNumAICores - kOptCoopDispAiv0));
        const uint32_t num_sh_m_blks = kHasSharedExperts ? cdiv(num_tokens, BLOCK_M) : 0u;
        const uint32_t expected_arrivals =
            s4_min(kConfig.num_experts / kConfig.num_ranks, kNumAICores) * kCountArrivalBit;
        const auto routed_m_block_count_ptr = kWs.routed_m_block_count.get_ptr(buffer);
        bool meta_notified = false;
        uint32_t num_routed_m_blocks = 0u;
        const auto try_notify_meta = [&]() __aicore__ {
            if (!meta_notified) {
                const uint32_t packed = asc_load_dev(routed_m_block_count_ptr);
                if ((packed & ~kCountValueMask) == expected_arrivals) {
                    num_routed_m_blocks = packed & kCountValueMask;
                    asc_store_dev(kWs.progress.metadata_ready.get_ptr(buffer, core_idx), kMetadataComplete);
                    notify_intra<PIPE_S, 0>(kMetadataFull);
                    trace_stamp(buffer, core_idx, 1);
                    meta_notified = true;
                }
            }
        };

        notify<PIPE_MTE3, PIPE_MTE2, kAiv0DispStages>(kAiv0DispEmpty);
        ExpertCursor cursor{};
        __gm__ uint32_t* src_m_end = nullptr;
        uint32_t src_m_stride = 1u;
        uint32_t stg = 0u;
        const uint64_t meta_bank_offset = st.active_bank * kWs.fast_bank_elems;
        (void)prof_raw;

        for (uint32_t pool_blk = 0u; pool_blk < kCoopBlocks; ++pool_blk) {
            uint32_t expert_m_begin = 0u;
            uint32_t valid_m = 0u;
            while (true) {
                try_notify_meta();
                if (meta_notified && pool_blk >= num_routed_m_blocks) {
                    break;
                }
                valid_m = cursor.advance_to(buffer, pool_blk, &expert_m_begin, !meta_notified);
                if (valid_m > 0u) {
                    break;
                }
                backoff(16u);
            }
            if (meta_notified && pool_blk >= num_routed_m_blocks) {
                break;
            }
            if (expert_m_begin == 0u) {
                src_m_end = kWs.expert_src_m_end.get_ptr(buffer, cursor.local_expert_idx * kConfig.src_m_end_gm_stride);
                for (uint32_t r = 0u; r < kConfig.num_ranks; r += kDCacheLineBytes / sizeof(uint32_t)) {
                    __asc_aicore::asc_dcci_single(src_m_end + r);
                }
                src_m_stride = asc_load_dev(kWs.expert_src_m_stride.get_ptr(buffer, cursor.local_expert_idx));
            }
            const uint32_t src_m_step = kRowStride * src_m_stride % cursor.num_expert_tokens;
            uint32_t src_m_idx = static_cast<uint64_t>(expert_m_begin + disp_id) * src_m_stride % cursor.num_expert_tokens;
            uint32_t src_rank_idx = 0u;

            if constexpr (kOptDispPipe) {
                constexpr uint32_t kMaxAiv0Rows = cdiv(BLOCK_M, kRowStride);
                struct CoopPipeRow {
                    uint64_t pool_m_idx;
                    uint64_t ring_m_idx;
                    uint64_t token_metadata;
                    uint32_t cur_rank;
                    uint32_t src_token_idx;
                    uint8_t is_urma;
                };
                CoopPipeRow rows[kMaxAiv0Rows];
                const uint32_t n_rows = (disp_id < valid_m) ? cdiv(valid_m - disp_id, kRowStride) : 0u;
                const uint32_t base_s = stg;
                uint32_t issue_i = 0u;
                const auto issue_coop = [&](uint32_t q) __aicore__ {
                    const uint32_t m_in = disp_id + q * kRowStride;
                    const uint32_t s = (base_s + q) & 1u;
                    while (src_m_idx >= src_m_end[src_rank_idx]) {
                        ++src_rank_idx;
                    }
                    const uint32_t peer_begin = src_rank_idx == 0u ? 0u : src_m_end[src_rank_idx - 1u];
                    const uint32_t src_slot_idx = src_m_idx - peer_begin;
                    const uint32_t cur_rank = src_rank_idx;
                    src_m_idx += src_m_step;
                    if (src_m_idx >= cursor.num_expert_tokens) {
                        src_m_idx -= cursor.num_expert_tokens;
                        src_rank_idx = 0u;
                    }
                    const uint64_t pool_m_idx = static_cast<uint64_t>(pool_blk) * BLOCK_M + m_in;
                    const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pool_blk, m_in);
                    const auto metadata_ptr = kWs.fast_src_metadata.get_ptr(
                        buffer, meta_bank_offset + kConfig.get_src_metadata_idx(
                                    cursor.local_expert_idx, cur_rank, src_slot_idx, kConfig.fast_slots));
                    uint64_t token_metadata = 0ull;
                    wait_until([&]() __aicore__ {
                        try_notify_meta();
                        if (((token_metadata = asc_load_dev(metadata_ptr)) & kRecordArrivalBit) != 0ull) {
                            return true;
                        }
                        backoff(16u);
                        return false;
                    }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                    asc_store_dev(metadata_ptr, uint64_t{0});
                    token_metadata &= ~uint64_t{kRecordArrivalBit};
                    const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
                    const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;
#if TL_S4_DISPATCH_URMA
                    const bool use_dispatch_urma =
                        (kDispatchUrmaExperts == 0u || cursor.local_expert_idx < kDispatchUrmaExperts) &&
                        (((urma_peer_mask >> cur_rank) & 1ull) != 0ull);
#else
                    constexpr bool use_dispatch_urma = false;
#endif
                    rows[q] = {pool_m_idx, ring_m_idx, token_metadata, cur_rank, src_token_idx,
                               static_cast<uint8_t>(use_dispatch_urma ? 1u : 0u)};
                    if constexpr (kSimPullDelayCycles != 0) {
                        if (cur_rank != rank_idx) {
                            backoff(kSimPullDelayCycles);
                        }
                    }
                    wait<PIPE_MTE3, PIPE_MTE2>(kAiv0DispEmpty, s);
                    auto* stage_ub = reinterpret_cast<__ubuf__ uint8_t*>(
                        kAiv0DispTokBase + static_cast<uintptr_t>(s) * kAiv0DispStageBytes);
#if TL_S4_DISPATCH_URMA
                    if (use_dispatch_urma) {
                        const auto pkt_gm = kWs.dispatch_urma_recv.get_ptr(
                            buffer,
                            ((static_cast<uint64_t>(disp_bank) * kConfig.num_ranks + cur_rank) *
                                 kConfig.num_max_tokens_per_rank +
                             src_token_idx) *
                                kAiv0DispRowBytes);
                        copy_gm_to_ub(stage_ub, pkt_gm, 1u, kAiv0DispRowBytes, kAiv0DispRowBytes,
                                      asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
                    } else
#endif
                    {
                        const auto remote_base = sym_map(buffer, cur_rank, ub_offsets);
                        copy_gm_to_ub(
                            stage_ub,
                            reinterpret_cast<__gm__ uint8_t*>(
                                kWs.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden)),
                            1u, kConfig.hidden, kConfig.hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        copy_gm_to_ub(
                            reinterpret_cast<__ubuf__ int16_t*>(stage_ub + kConfig.hidden),
                            kWs.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                            1u, kConfig.num_input_sf_pairs, sf_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        notify<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, s);
                    }
                };
                for (uint32_t comp_i = 0u; comp_i < n_rows; ++comp_i) {
                    while (issue_i < n_rows && issue_i < comp_i + 2u) {
                        issue_coop(issue_i++);
                    }
                    const auto& r = rows[comp_i];
                    const uint32_t s = (base_s + comp_i) & 1u;
                    auto* stage_ub = reinterpret_cast<__ubuf__ uint8_t*>(
                        kAiv0DispTokBase + static_cast<uintptr_t>(s) * kAiv0DispStageBytes);
#if TL_S4_DISPATCH_URMA
                    if (r.is_urma != 0u) {
                        const auto pkt_gm = kWs.dispatch_urma_recv.get_ptr(
                            buffer,
                            ((static_cast<uint64_t>(disp_bank) * kConfig.num_ranks + r.cur_rank) *
                                 kConfig.num_max_tokens_per_rank +
                             r.src_token_idx) *
                                kAiv0DispRowBytes);
                        wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
                        const auto pkt_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(stage_ub);
                        constexpr uint32_t kU64PerChunk = kAiv0DispChunkBytes / sizeof(uint64_t);
                        uint64_t pending_chunks = 0ull;
                        #pragma unroll
                        for (uint32_t c = 0u; c < kAiv0DispNumChunks; ++c) {
                            if (pkt_u64[c * kU64PerChunk + (kU64PerChunk - 1u)] == kCombineSentinelU64) {
                                pending_chunks |= uint64_t{1} << c;
                            }
                        }
                        if (pending_chunks != 0ull) {
                            constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                            auto* probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(stage_ub);
                            const auto tail_gm = pkt_gm + (kAiv0DispChunkBytes - kDataBlockBytes);
                            wait_until([&]() __aicore__ {
                                try_notify_meta();
                                backoff(16u);
                                asc_copy_gm2ub_align(
                                    stage_ub, tail_gm, kAiv0DispNumChunks, kDataBlockBytes, 0, 0, false,
                                    asc_load_l2_cache_mode::NOTALLOC_KEEP, kAiv0DispChunkBytes, kDataBlockBytes);
                                notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
                                wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
                                for (uint64_t m = pending_chunks; m != 0ull; m &= m - 1ull) {
                                    const uint32_t c = static_cast<uint32_t>(asc_ffz(~m));
                                    if (probe_u64[c * kU64PerBlock + (kU64PerBlock - 1u)] != kCombineSentinelU64) {
                                        pending_chunks &= ~(uint64_t{1} << c);
                                    }
                                }
                                return pending_chunks == 0ull;
                            }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                            copy_gm_to_ub(stage_ub, pkt_gm, 1u, kAiv0DispRowBytes, kAiv0DispRowBytes,
                                          asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            notify<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, s);
                            wait<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, s);
                        }
                        copy_ub_to_gm(
                            reinterpret_cast<__gm__ uint8_t*>(
                                kWs.routed.l1_acts.data.get_ptr(buffer, r.ring_m_idx * kConfig.hidden)),
                            stage_ub, 1u, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.sf.get_ptr(buffer, r.ring_m_idx * kConfig.num_input_sf_pairs),
                            reinterpret_cast<__ubuf__ int16_t*>(stage_ub + kConfig.hidden),
                            1u, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                        notify<PIPE_MTE3, PIPE_MTE2>(kAiv0DispEmpty, s);
                    } else
#endif
                    {
                        wait<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, s);
                        copy_ub_to_gm(
                            reinterpret_cast<__gm__ uint8_t*>(
                                kWs.routed.l1_acts.data.get_ptr(buffer, r.ring_m_idx * kConfig.hidden)),
                            stage_ub, 1u, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.sf.get_ptr(buffer, r.ring_m_idx * kConfig.num_input_sf_pairs),
                            reinterpret_cast<__ubuf__ int16_t*>(stage_ub + kConfig.hidden),
                            1u, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                        notify<PIPE_MTE3, PIPE_MTE2>(kAiv0DispEmpty, s);
                    }
                    const uint32_t tidx = static_cast<uint32_t>(r.token_metadata);
                    const uint64_t combine_m_idx = kConfig.get_combine_m_idx(tidx % kConfig.num_topk, tidx / kConfig.num_topk);
                    if constexpr (!kSGLangSharedExpert) {
                        asc_store_dev(kWs.routed.topk_weights.get_ptr<uint32_t>(buffer, r.pool_m_idx),
                                      static_cast<uint32_t>(r.token_metadata >> 32));
                    }
                    asc_store_dev(kWs.routed.src_metadata.get_ptr(buffer, r.pool_m_idx),
                                  static_cast<uint32_t>(combine_m_idx) | (r.cur_rank << 24));
                    try_notify_meta();
                }
                stg = (base_s + n_rows) & 1u;
            } else {
                for (uint32_t m_in = disp_id; m_in < valid_m; m_in += kRowStride) {
                    while (src_m_idx >= src_m_end[src_rank_idx]) {
                        ++src_rank_idx;
                    }
                    const uint32_t peer_begin = src_rank_idx == 0u ? 0u : src_m_end[src_rank_idx - 1u];
                    const uint32_t src_slot_idx = src_m_idx - peer_begin;
                    const uint32_t cur_rank = src_rank_idx;
                    src_m_idx += src_m_step;
                    if (src_m_idx >= cursor.num_expert_tokens) {
                        src_m_idx -= cursor.num_expert_tokens;
                        src_rank_idx = 0u;
                    }
                    const uint64_t pool_m_idx = static_cast<uint64_t>(pool_blk) * BLOCK_M + m_in;
                    const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pool_blk, m_in);
                    const auto metadata_ptr = kWs.fast_src_metadata.get_ptr(
                        buffer, meta_bank_offset + kConfig.get_src_metadata_idx(
                                    cursor.local_expert_idx, cur_rank, src_slot_idx, kConfig.fast_slots));
                    uint64_t token_metadata = 0ull;
                    wait_until([&]() __aicore__ {
                        try_notify_meta();
                        if (((token_metadata = asc_load_dev(metadata_ptr)) & kRecordArrivalBit) != 0ull) {
                            return true;
                        }
                        backoff(16u);
                        return false;
                    }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                    asc_store_dev(metadata_ptr, uint64_t{0});
                    token_metadata &= ~uint64_t{kRecordArrivalBit};

                    const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
                    const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;
                    const auto remote_base = sym_map(buffer, cur_rank, ub_offsets);
                    if constexpr (kSimPullDelayCycles != 0) {
                        if (cur_rank != rank_idx) {
                            backoff(kSimPullDelayCycles);
                        }
                    }

                    wait<PIPE_MTE3, PIPE_MTE2>(kAiv0DispEmpty, stg);
                    auto* stage_ub = reinterpret_cast<__ubuf__ uint8_t*>(
                        kAiv0DispTokBase + static_cast<uintptr_t>(stg) * kAiv0DispStageBytes);
#if TL_S4_DISPATCH_URMA
                    const bool use_dispatch_urma =
                        (kDispatchUrmaExperts == 0u || cursor.local_expert_idx < kDispatchUrmaExperts) &&
                        (((urma_peer_mask >> cur_rank) & 1ull) != 0ull);
                    if (use_dispatch_urma) {
                        const auto pkt_gm = kWs.dispatch_urma_recv.get_ptr(
                            buffer,
                            ((static_cast<uint64_t>(disp_bank) * kConfig.num_ranks + cur_rank) *
                                 kConfig.num_max_tokens_per_rank +
                             src_token_idx) *
                                kAiv0DispRowBytes);
                        copy_gm_to_ub(stage_ub, pkt_gm, 1u, kAiv0DispRowBytes, kAiv0DispRowBytes,
                                      asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                        wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                        const auto pkt_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(stage_ub);
                        constexpr uint32_t kU64PerChunk = kAiv0DispChunkBytes / sizeof(uint64_t);
                        uint64_t pending_chunks = 0ull;
                        #pragma unroll
                        for (uint32_t c = 0u; c < kAiv0DispNumChunks; ++c) {
                            if (pkt_u64[c * kU64PerChunk + (kU64PerChunk - 1u)] == kCombineSentinelU64) {
                                pending_chunks |= uint64_t{1} << c;
                            }
                        }
                        if (pending_chunks != 0ull) {
                            constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                            auto* probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(stage_ub);
                            const auto tail_gm = pkt_gm + (kAiv0DispChunkBytes - kDataBlockBytes);
                            wait_until([&]() __aicore__ {
                                try_notify_meta();
                                backoff(16u);
                                asc_copy_gm2ub_align(
                                    stage_ub, tail_gm, kAiv0DispNumChunks, kDataBlockBytes, 0, 0, false,
                                    asc_load_l2_cache_mode::NOTALLOC_KEEP, kAiv0DispChunkBytes, kDataBlockBytes);
                                notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                                wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                                for (uint64_t m = pending_chunks; m != 0ull; m &= m - 1ull) {
                                    const uint32_t c = static_cast<uint32_t>(asc_ffz(~m));
                                    if (probe_u64[c * kU64PerBlock + (kU64PerBlock - 1u)] != kCombineSentinelU64) {
                                        pending_chunks &= ~(uint64_t{1} << c);
                                    }
                                }
                                return pending_chunks == 0ull;
                            }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                            copy_gm_to_ub(stage_ub, pkt_gm, 1u, kAiv0DispRowBytes, kAiv0DispRowBytes,
                                          asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            notify<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, stg);
                            wait<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, stg);
                        }
                        copy_ub_to_gm(
                            reinterpret_cast<__gm__ uint8_t*>(
                                kWs.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden)),
                            stage_ub, 1u, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                            reinterpret_cast<__ubuf__ int16_t*>(stage_ub + kConfig.hidden),
                            1u, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                        notify<PIPE_MTE3, PIPE_MTE2>(kAiv0DispEmpty, stg);
                    } else
#endif
                    {
                        copy_gm_to_ub(
                            stage_ub,
                            reinterpret_cast<__gm__ uint8_t*>(
                                kWs.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden)),
                            1u, kConfig.hidden, kConfig.hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        copy_gm_to_ub(
                            reinterpret_cast<__ubuf__ int16_t*>(stage_ub + kConfig.hidden),
                            kWs.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                            1u, kConfig.num_input_sf_pairs, sf_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        notify<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, stg);
                        wait<PIPE_MTE2, PIPE_MTE3>(kAiv0DispFull, stg);
                        copy_ub_to_gm(
                            reinterpret_cast<__gm__ uint8_t*>(
                                kWs.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden)),
                            stage_ub, 1u, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                            reinterpret_cast<__ubuf__ int16_t*>(stage_ub + kConfig.hidden),
                            1u, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                        notify<PIPE_MTE3, PIPE_MTE2>(kAiv0DispEmpty, stg);
                    }
                    stg ^= 1u;

                    const uint64_t combine_m_idx = kConfig.get_combine_m_idx(token_topk_idx % kConfig.num_topk, src_token_idx);
                    if constexpr (!kSGLangSharedExpert) {
                        asc_store_dev(kWs.routed.topk_weights.get_ptr<uint32_t>(buffer, pool_m_idx),
                                      static_cast<uint32_t>(token_metadata >> 32));
                    }
                    asc_store_dev(kWs.routed.src_metadata.get_ptr(buffer, pool_m_idx),
                                  static_cast<uint32_t>(combine_m_idx) | (cur_rank << 24));
                    try_notify_meta();
                }
            }

            notify<PIPE_MTE3, PIPE_S>(kCommDone);
            wait<PIPE_MTE3, PIPE_S>(kCommDone);
            asc_sync_data_barrier(DSB_DDR);
            const auto progress = kWs.progress.blocks.get_ptr(
                buffer, kConfig.get_progress_idx(kDispatched, num_sh_m_blks + pool_blk, core_idx % kNumProgressShards, kWs.num_max_progress_blocks));
            asc_atomic_add(progress, uint32_t{1});
            try_notify_meta();
        }

        wait<PIPE_MTE3, PIPE_MTE2, kAiv0DispStages>(kAiv0DispEmpty);
        if (!meta_notified) {
            while (!meta_notified) {
                try_notify_meta();
                if (!meta_notified) {
                    backoff(16u);
                }
            }
        }
        st.num_routed_m_blocks = num_routed_m_blocks;
        st.metadata_ready = 1u;
        if constexpr (kOptCoopW1Preload && kConfig.hidden >= 4u * BLOCK_K) {
            if (did_fp4_preload) {
                asc_sync_data_barrier(DSB_DDR);
                const uint32_t total_e0 =
                    asc_load_dev(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u)) & kCountValueMask;
                if (total_e0 > 0u) {
                    st.early_e0_preloaded = 1u;
                    st_stages[3] = 2;
                } else {
                    #pragma unroll
                    for (uint32_t kb = 0u; kb < 4u; ++kb) {
                        wait<PIPE_MTE2, PIPE_V>(kFP4Full, kb);
                        notify<PIPE_V, PIPE_MTE2>(kFP4Empty, kb);
                    }
                    st.early_e0_preloaded = 0u;
                    st_stages[3] = 0;
                }
            }
        }
        return static_cast<int32_t>(num_routed_m_blocks);
    }
}

__aicore__ inline void aiv0_process_task_ll(
    __cbuf__ fp8_e4_t* l1b_base,
    __gm__ const int8_t* w_base,
    uint32_t weight_block_idx,
    uint32_t num_k,
    int32_t l2_hint,
    int32_t* st_stages,
    __gm__ uint8_t* prof_buf = nullptr,
    int64_t* prof_raw = nullptr,
    int32_t sample_k = 1) {
    constexpr uint32_t kNZStripeBytes = 256u;
    constexpr uint32_t kStripeBlocks = kNZStripeBytes / kDataBlockBytes;  // 8
    const auto* weight_data = reinterpret_cast<__gm__ const uint8_t*>(w_base) +
                              static_cast<uint64_t>(weight_block_idx) * BLOCK_N * (num_k / 2);
    const auto cache_hint = static_cast<asc_load_l2_cache_mode>(l2_hint);
    uint32_t fp4_stage_idx = static_cast<uint32_t>(st_stages[0]);
    uint32_t nz_stage_idx = static_cast<uint32_t>(st_stages[1]);
    uint32_t l1b_stage_idx = static_cast<uint32_t>(st_stages[2]);
    const int32_t preload_mode = (kOptEarlyE0 || kOptW1Preload || kOptCoopW1Preload) ? st_stages[3] : 0;
    if constexpr (kOptEarlyE0 || kOptW1Preload || kOptCoopW1Preload) {
        if (preload_mode != 0) {
            st_stages[3] = 0;
        }
    }

    for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
        const uint32_t kb = k_idx / BLOCK_K;
#if TL_S4_PROF_ENABLE
        const bool prof_kb = (prof_raw != nullptr) && (sample_k != 0) && (kb < 2u || (k_idx + BLOCK_K) >= num_k);
        int64_t* pr_kb = prof_kb ? prof_raw : nullptr;
#else
        int64_t* pr_kb = nullptr;
        (void)prof_buf; (void)prof_raw; (void)sample_k;
#endif
        auto* fp4_ptr = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(fp4_stage_idx) * 32768u);
        auto* nz_ptr = reinterpret_cast<__ubuf__ uint8_t*>(131072u + static_cast<uintptr_t>(nz_stage_idx) * kNZStripeBytes);
        auto* l1b_ptr = reinterpret_cast<__cbuf__ uint8_t*>(l1b_base) + static_cast<uint64_t>(l1b_stage_idx) * 65536u;

        if (preload_mode == 0 || kb >= 4u) {
            TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0Fp4Gm2UbBegin, kb, weight_block_idx, fp4_stage_idx);
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            copy_gm_to_ub(fp4_ptr, const_cast<__gm__ uint8_t*>(weight_data + static_cast<uint64_t>(k_idx) * (BLOCK_N / 2)),
                          1, 32768u, 32768u, cache_hint);
            notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
            TL_S4_PROF_SYNC_MTE2(pr_kb);
            TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0Fp4Gm2UbEnd, kb, weight_block_idx, fp4_stage_idx);
        }
        if (preload_mode != 1 || kb >= 2u) {
            TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0Fp4DequantBegin, kb, weight_block_idx, nz_stage_idx);
            wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
            wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
            vf_cast_fp4_to_fp8_scaled_64k_interleaved(fp4_ptr, nz_ptr);
            notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
            TL_S4_PROF_SYNC_V(pr_kb);
            TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0Fp4DequantEnd, kb, weight_block_idx, nz_stage_idx);
        }
        TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0WaitL1BEmptyBegin, kb, l1b_stage_idx, 0u);

        wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
        wait_intra<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
        TL_S4_PROF_SYNC_MTE3(pr_kb);
        TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0WaitL1BEmptyEnd, kb, l1b_stage_idx, 0u);
        TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0NzUb2L1Begin, kb, l1b_stage_idx, 0u);
        asc_copy_ub2l1(l1b_ptr, nz_ptr, 65536u / kNZStripeBytes, kStripeBlocks, kStripeBlocks, 0u);
        notify_intra<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
        notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
        TL_S4_PROF_SYNC_MTE3(pr_kb);
        TL_S4_PROF_EV(prof_buf, pr_kb, tl_mega_s4_prof::kEvAiv0NzUb2L1End, kb, l1b_stage_idx, 0u);

        fp4_stage_idx = (fp4_stage_idx + 1u) & 3u;
        nz_stage_idx ^= 1u;
        l1b_stage_idx = (l1b_stage_idx == 2u) ? 0u : (l1b_stage_idx + 1u);
    }

    st_stages[0] = static_cast<int32_t>(fp4_stage_idx);
    st_stages[1] = static_cast<int32_t>(nz_stage_idx);
    st_stages[2] = static_cast<int32_t>(l1b_stage_idx);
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
    float rms_eps,
    int64_t* prof_raw = nullptr) {
    if constexpr (!kLowLatency) {
        auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
        // UB [0..128K): ub_fp4 (4x32K), UB [128K..192K): ub_nz (64K), UB [192K..256K): early reduce
        constexpr auto ub_reduce_inputs = make_reduce_buffer<false>(192 * 1024, UBSizeBytes);
        advance_combine_reduce<false>(buffer, output, num_tokens, st.active_bank, st.reduce, ub_reduce_inputs, rms_eps, rms_weight, 1,
                                      static_cast<uint32_t*>(nullptr), nullptr, nullptr, nullptr, nullptr, prof_raw);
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
    float rms_eps,
    int64_t* prof_raw = nullptr) {
    auto& st = *reinterpret_cast<Aiv0State*>(st_raw);
    trace_stamp(buffer, core_idx, 2);
    if constexpr (kLowLatency && !kSentinel) {
        if constexpr (!kHasRMSNorm) {
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages()>(kReduceEmpty);
        } else {
            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, 0);
        }
        asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
    }
    combine_reduce_final(buffer, output, num_tokens, rank_idx, kCanAiv0StaticPreReduce ? core_idx : (2 * core_idx), st.active_bank, st.prev_tokens,
                         st.reduce, rms_weight, rms_eps, []() __aicore__ { return true; }, prof_raw);
    if constexpr (kLowLatency && !kSentinel) {
        asc_sync_inter_wait(PIPE_V, kCombinePushRetiredID);
    }
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    if constexpr (kSentinel) {
        asc_sync_data_barrier(DSB_DDR);
    }
    trace_stamp(buffer, core_idx, 3);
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
    1, kDataBlockBytes / sizeof(uint64_t), UBSizeBytes - ((kLowLatency && !kSentinel) ? kDataBlockBytes : 0u));
static_assert(kUbPushToken.offset(kNumPushStagesWithEarlyReduce) <= kUbReadySentinel.addr,
              "AIV1 push UB overflow in Stage 4");
inline constexpr auto kAiv1UbReduceInputs =
    make_reduce_buffer<false>(kUbPushToken.offset(kNumPushStagesWithEarlyReduce), UBSizeBytes);
inline constexpr uint32_t kAiv1NumPushStagesInUB =
    (kUbReadySentinel.addr - kUbPushToken.addr) / kUbPushToken.size_per_stage();
inline constexpr uint32_t kAiv1NumPushStages =
    kCombineUrma
        ? 3u
        : (kLowLatency ? (kAiv1NumPushStagesInUB < kNumPushStagesMax ? kAiv1NumPushStagesInUB : kNumPushStagesMax)
                       : kNumPushStagesWithEarlyReduce);

#if TL_S4_COMBINE_URMA
using Aiv1JettyState = urma::State<kWs.config.num_ranks>;
inline constexpr uint32_t kUbJettyStateAddr = aligned(static_cast<uint32_t>(kUbPushToken.offset(kAiv1NumPushStages)), 32u);
inline constexpr uint32_t kUbWqeAddr = aligned(kUbJettyStateAddr + static_cast<uint32_t>(sizeof(Aiv1JettyState)), 64u);
static_assert(aligned(static_cast<uint32_t>(sizeof(Aiv1JettyState)), kDataBlockBytes) <= kJettyCacheBytesPerCore,
              "URMA JettyState exceeds kJettyCacheBytesPerCore");
static_assert(kUbWqeAddr + (kCombineWqeRows + 1u) * urma::kNumWQEBBBytes <= UBSizeBytes,
              "AIV1 URMA WQE UB overflow");
#if TL_S4_DISPATCH_URMA
inline constexpr uint32_t kDispatchSentinelChunkBytes = Workspace::kDispatchSentinelChunkBytes;
inline constexpr uint32_t kDispatchNumBanks = Workspace::kDispatchNumBanks;
inline constexpr uint32_t kDispatchRowBytes = kWs.dispatch_row_bytes;
inline constexpr uint32_t kDispatchNumChunks = kDispatchRowBytes / kDispatchSentinelChunkBytes;
static_assert(kDispatchNumChunks >= 1u && kDispatchNumChunks <= 64u, "kDispatchNumChunks out of range");
static_assert(kWs.config.hidden % kAiv1UBAlign == 0u, "TL_S4_DISPATCH_URMA requires hidden % 32 == 0");
static_assert((kWs.config.num_input_sf_pairs * sizeof(int16_t)) % kAiv1UBAlign == 0u,
              "TL_S4_DISPATCH_URMA requires sf_bytes % 32 == 0");
inline constexpr ub_ptr<uint8_t> kUbDispatchPack(
    1, kDispatchRowBytes, aligned(kUbWqeAddr + (kCombineWqeRows + 1u) * urma::kNumWQEBBBytes, 64u));
inline constexpr ub_ptr<uint64_t> kUbDispatchSentinel(
    1, kDataBlockBytes / sizeof(uint64_t), aligned(kUbDispatchPack.offset(kNumPullStages), 32u));
static_assert(kUbDispatchSentinel.offset(1) <= UBSizeBytes, "AIV1 Dispatch URMA UB overflow");
#endif
#endif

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
    uint32_t l1_ub_stage = 0;
};

struct CombinePushState {
    ExpertCursor expert{};
    uint32_t stage_idx = 0;
    uint32_t pool_block_idx = 0;
    uint32_t m_idx_in_block = 0;
    uint32_t valid_m = 0;
};

struct Aiv1State {
    uint64_t active_bank = 0;
    uint64_t current_epoch = 0;
    uint32_t prev_tokens = 0;
    uint32_t num_routed_m_blocks = 0;
    uint32_t metadata_ready = 0;
    uint32_t num_shared_m_blocks = 0;
    uint64_t published_prefix = 0;
    uint32_t prev_prog[6]{0, 0, 0, 0, 0, 0};
#if TL_S4_COMBINE_URMA
    urma::JettyCtrl urma{};
#endif
#if TL_S4_DISPATCH_URMA
    uint32_t disp_bank = 0;
    uint32_t disp_reset_pending = 0;
#endif
    uint32_t e0_pending_mask = 0;
    uint32_t e0_stream_done = 0;
    uint32_t e0_pull_synced = 0;
    DispatchPullState pull{};
    EpilogueState epi{};
    CombinePushState push{};
    CombineReduceState reduce{};
};

static_assert(sizeof(AicState) <= 16 * sizeof(int64_t), "AicState overflow");
static_assert(sizeof(Aiv0State) <= (96u + kWs.config.num_ranks) * sizeof(int64_t), "Aiv0State overflow");
static_assert(sizeof(Aiv1State) <= (96u + kWs.config.num_ranks) * sizeof(int64_t), "Aiv1State overflow");

__aicore__ inline void aiv1_publish_block_progress(
    __gm__ uint8_t* buffer, uint32_t core_idx, ProgressStage stage, uint32_t slot_idx) {
    const auto progress = kWs.progress.blocks.get_ptr(
        buffer, kWs.config.get_progress_idx(stage, slot_idx, core_idx % kNumProgressShards, kWs.num_max_progress_blocks));
    if (stage == kLinear2Ready) {
        asc_atomic_add(progress, uint32_t{1});
        return;
    }
    if constexpr (kOptScalarDispPub) {
        if (stage == kDispatched) {
            notify<PIPE_MTE3, PIPE_S>(kCommDone);
            wait<PIPE_MTE3, PIPE_S>(kCommDone);
            asc_sync_data_barrier(DSB_DDR);
            asc_atomic_add(progress, uint32_t{1});
            return;
        }
    }
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_pipe(PIPE_MTE3);
    asc_set_atomic_add_int32();
    copy_ub_to_gm(progress, kUbProgressDelta.ptr(), 1, kUbProgressDelta.shape_n, kAiv1UBAlign,
                  asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
    asc_set_atomic_none();
}

#if TL_S4_OPT_META_URMA
__aicore__ inline void aiv1_copy_meta_intranode(
    __gm__ uint8_t* buffer, uint32_t dst_rank, uint64_t remote_dst_off, __gm__ uint8_t* src_gm, uint32_t num_bytes) {
    const auto remote_dst = sym_map(buffer, dst_rank, kUbOffsets.ptr()) + remote_dst_off;
    constexpr uint32_t kChunkMax = 4096u;
    for (uint32_t off = 0u; off < num_bytes; off += kChunkMax) {
        const uint32_t len = s4_min(kChunkMax, num_bytes - off);
        wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, 0u);
        copy_gm_to_ub(kUbPullToken[0].ptr(), src_gm + off, 1, len, len, asc_load_l2_cache_mode::NOTALLOC_KEEP);
        notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, 0u);
        wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, 0u);
        copy_ub_to_gm(remote_dst + off, kUbPullToken[0].ptr(), 1, len, len, kWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, 0u);
    }
}

#if TL_S4_COMBINE_URMA
__aicore__ inline void aiv1_send_meta_urma(
    __gm__ uint8_t* buffer,
    Aiv1State& st,
    urma::JettyView<kWs.config.num_ranks, kCombineWqeRows + 1u>& jetty,
    uint32_t rank_idx,
    uint32_t core_idx) {
    if constexpr (!kOptMetaUrma) {
        (void)buffer; (void)st; (void)jetty; (void)rank_idx; (void)core_idx;
        return;
    } else {
        constexpr auto& kConfig = kWs.config;
        constexpr uint32_t kNumExpertsPerRank = kConfig.num_experts / kConfig.num_ranks;
        constexpr uint32_t kNumCountsPerSector = kL2SectorBytes / sizeof(uint32_t);
        constexpr uint32_t kNumMetaCores = s4_min(
            s4_max(kConfig.num_ranks, cdiv(kConfig.num_experts, kNumCountsPerSector)), kNumAICores);
        if (core_idx >= kNumMetaCores) {
            return;
        }
        const uint32_t expert_begin = core_idx * kConfig.num_experts / kNumMetaCores;
        const uint32_t expert_end = (core_idx + 1u) * kConfig.num_experts / kNumMetaCores;
        const uint32_t dst_rank_begin = expert_begin / kNumExpertsPerRank;
        const uint32_t dst_rank_end = cdiv(expert_end, kNumExpertsPerRank);
        const uint64_t remote_recv_off =
            kWs.meta_urma_recv.offset +
            (st.active_bank * kConfig.num_ranks + rank_idx) * static_cast<uint64_t>(kWs.meta_slot_bytes);
        auto* jetty_state = jetty.state;
        const uint32_t batch_cap = s4_min(st.urma.batch_rows, jetty_state->sq_depth - 4u);

        for (uint32_t dst_r = dst_rank_begin; dst_r < dst_rank_end; ++dst_r) {
            const auto ready_ptr = kWs.meta_pack_ready.get_ptr(buffer, dst_r);
            uint64_t packed = 0ull;
            wait_until([&]() __aicore__ {
                packed = asc_load_dev(ready_ptr);
                if ((packed >> 16) == st.current_epoch) {
                    return true;
                }
                backoff(16u);
                return false;
            }, [&]() __aicore__ { print_local_timeout(rank_idx); });
            asc_sync_data_barrier(DSB_DDR);
            const uint32_t n_chunks = static_cast<uint32_t>(packed & 0xFFFFu);
            const uint32_t num_bytes = n_chunks * kMetaChunkBytes;
            auto* src_gm = kWs.meta_urma_send.get_ptr(buffer, static_cast<uint64_t>(dst_r) * kWs.meta_slot_bytes);
            if (jetty.has_peer(dst_r)) {
                if (st.urma.num_written_wqes == 0u) {
                    if (jetty_state->head - jetty_state->start_head + 6u >= jetty_state->sq_depth ||
                        jetty_state->completions - jetty_state->completed + 1u >= jetty_state->cq_depth) {
                        jetty.submit(true);
                        jetty.retire();
                    }
                    jetty.begin_stage(jetty_state->head);
                }
                jetty_state->head = jetty.write_at(jetty_state->head, dst_r, remote_recv_off, src_gm, num_bytes);
                if (st.urma.num_written_wqes == batch_cap) {
                    jetty.submit(false);
                }
            } else {
                aiv1_copy_meta_intranode(buffer, dst_r, remote_recv_off, src_gm, num_bytes);
            }
        }
        if (st.urma.num_written_wqes > 0u) {
            jetty.submit(false);
        }
    }
}
#else
__aicore__ inline void aiv1_send_meta_intranode_only(
    __gm__ uint8_t* buffer, Aiv1State& st, uint32_t rank_idx, uint32_t core_idx) {
    if constexpr (!kOptMetaUrma) {
        (void)buffer; (void)st; (void)rank_idx; (void)core_idx;
        return;
    } else {
        constexpr auto& kConfig = kWs.config;
        constexpr uint32_t kNumExpertsPerRank = kConfig.num_experts / kConfig.num_ranks;
        constexpr uint32_t kNumCountsPerSector = kL2SectorBytes / sizeof(uint32_t);
        constexpr uint32_t kNumMetaCores = s4_min(
            s4_max(kConfig.num_ranks, cdiv(kConfig.num_experts, kNumCountsPerSector)), kNumAICores);
        if (core_idx >= kNumMetaCores) {
            return;
        }
        const uint32_t expert_begin = core_idx * kConfig.num_experts / kNumMetaCores;
        const uint32_t expert_end = (core_idx + 1u) * kConfig.num_experts / kNumMetaCores;
        const uint32_t dst_rank_begin = expert_begin / kNumExpertsPerRank;
        const uint32_t dst_rank_end = cdiv(expert_end, kNumExpertsPerRank);
        const uint64_t remote_recv_off =
            kWs.meta_urma_recv.offset +
            (st.active_bank * kConfig.num_ranks + rank_idx) * static_cast<uint64_t>(kWs.meta_slot_bytes);
        for (uint32_t dst_r = dst_rank_begin; dst_r < dst_rank_end; ++dst_r) {
            const auto ready_ptr = kWs.meta_pack_ready.get_ptr(buffer, dst_r);
            uint64_t packed = 0ull;
            wait_until([&]() __aicore__ {
                packed = asc_load_dev(ready_ptr);
                if ((packed >> 16) == st.current_epoch) {
                    return true;
                }
                backoff(16u);
                return false;
            }, [&]() __aicore__ { print_local_timeout(rank_idx); });
            asc_sync_data_barrier(DSB_DDR);
            const uint32_t num_bytes = static_cast<uint32_t>(packed & 0xFFFFu) * kMetaChunkBytes;
            auto* src_gm = kWs.meta_urma_send.get_ptr(buffer, static_cast<uint64_t>(dst_r) * kWs.meta_slot_bytes);
            aiv1_copy_meta_intranode(buffer, dst_r, remote_recv_off, src_gm, num_bytes);
        }
    }
}
#endif
#endif

#if TL_S4_DISPATCH_URMA
__aicore__ inline void aiv1_launch_dispatch_urma(
    __gm__ uint8_t* buffer,
    Aiv1State& st,
    urma::JettyView<kWs.config.num_ranks, kCombineWqeRows + 1u>& jetty,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    int64_t* prof_raw = nullptr) {
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaLaunchBegin, kDispatchUrmaExperts, 0u, 0u);
    uint32_t prof_wqes_sent = 0u;
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kExpertsPerRank = kConfig.num_experts / kConfig.num_ranks;
    constexpr uint32_t kSfBytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
    constexpr uint32_t kPayloadBytes = kConfig.hidden + kSfBytes;
    auto* jetty_state = jetty.state;
    // Zero-pad the tail bytes once; DMA copies below only touch [0 .. kPayloadBytes).
    // The final 512B chunk's last 8 bytes are therefore always 0 (never 0xFF sentinel).
    constexpr uint32_t kTailU64s = (kDispatchRowBytes - kPayloadBytes) / sizeof(uint64_t);
    constexpr bool kBatchDispLaunch = kOptStreamE0;
    constexpr uint32_t kNumPackStages = kBatchDispLaunch ? kNumPullStages : 1u;
    #pragma unroll
    for (uint32_t ps = 0u; ps < kNumPackStages; ++ps) {
        auto* tail_u64 = reinterpret_cast<__ubuf__ uint64_t*>(kUbDispatchPack[ps].ptr() + kPayloadBytes);
        #pragma unroll 4
        for (uint32_t i = 0; i < kTailU64s; ++i) {
            tail_u64[i] = 0ull;
        }
    }
    asc_sync_data_barrier(DSB_UB);

    const uint64_t bank_rank_base =
        kWs.dispatch_urma_recv.offset +
        (static_cast<uint64_t>(st.disp_bank) * kConfig.num_ranks + rank_idx) * kConfig.num_max_tokens_per_rank *
            kDispatchRowBytes;

    uint32_t pack_s = 0u;
    for (uint32_t t = core_idx; t < num_tokens; t += kNumAICores) {
        uint64_t peer_mask = 0ull;
        const uint64_t topk_base = static_cast<uint64_t>(t) * kConfig.num_topk;
        #pragma unroll
        for (uint32_t k = 0; k < kConfig.num_topk; ++k) {
            const uint32_t expert_idx = asc_load_dev(kWs.input.topk_idx.get_ptr<uint32_t>(buffer, topk_base + k));
            if (expert_idx < kConfig.num_experts) {
                if constexpr (kDispatchUrmaExperts > 0u) {
                    if ((expert_idx % kExpertsPerRank) >= kDispatchUrmaExperts) {
                        continue;
                    }
                }
                const uint32_t dst_rank = expert_idx / kExpertsPerRank;
                if (jetty.has_peer(dst_rank)) {
                    peer_mask |= uint64_t{1} << dst_rank;
                }
            }
        }
        if (peer_mask == 0ull) {
            continue;
        }
        auto* pack_ub = kUbDispatchPack[pack_s].ptr();
        if constexpr (kBatchDispLaunch) {
            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, pack_s);
        }
        copy_gm_to_ub(
            pack_ub,
            reinterpret_cast<__gm__ uint8_t*>(kWs.input.acts.data.get_ptr(buffer, static_cast<uint64_t>(t) * kConfig.hidden)),
            1, kConfig.hidden, kConfig.hidden, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        copy_gm_to_ub(
            pack_ub + kConfig.hidden,
            reinterpret_cast<__gm__ uint8_t*>(kWs.input.acts.sf.get_ptr(buffer, static_cast<uint64_t>(t) * kConfig.num_input_sf_pairs)),
            1, kSfBytes, kSfBytes, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_MTE3>(kDispatchPackFull);
        wait<PIPE_MTE2, PIPE_MTE3>(kDispatchPackFull);

        const auto send_dst = kWs.dispatch_urma_send.get_ptr(buffer, static_cast<uint64_t>(t) * kDispatchRowBytes);
        copy_ub_to_gm(send_dst, pack_ub, 1, kDispatchRowBytes, kDispatchRowBytes, kWriteThroughShare);
        if constexpr (kBatchDispLaunch) {
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, pack_s);
            pack_s = (pack_s + 1u == kNumPullStages) ? 0u : (pack_s + 1u);
        }

        const uint64_t remote_dst_off = bank_rank_base + static_cast<uint64_t>(t) * kDispatchRowBytes;
        const uint32_t batch_cap = s4_min(st.urma.batch_rows, jetty_state->sq_depth - 4u);
        const uint32_t tok_need = s4_min(kConfig.num_topk, batch_cap);
        for (uint64_t m = peer_mask; m != 0ull; m &= m - 1ull) {
            if (st.urma.num_written_wqes == 0u) {
                if (jetty_state->head - jetty_state->start_head + tok_need + 4u >= jetty_state->sq_depth ||
                    jetty_state->completions - jetty_state->completed + 1u >= jetty_state->cq_depth) {
                    jetty.submit(true);
                    jetty.retire();
                }
                jetty.begin_stage(jetty_state->head);
            }
            const uint32_t dst_rank = static_cast<uint32_t>(asc_ffz(~m));
            jetty_state->head = jetty.write_at(jetty_state->head, dst_rank, remote_dst_off, send_dst, kDispatchRowBytes);
            ++prof_wqes_sent;
            if (st.urma.num_written_wqes == batch_cap) {
                jetty.submit(false);
            }
        }
        if constexpr (!kBatchDispLaunch) {
            // submit(false) waits for kCommDone (ensuring send_dst & WQE MTE3 stores finish) and rings doorbell.
            jetty.submit(false);
        }
    }
    if constexpr (kBatchDispLaunch) {
        if (st.urma.num_written_wqes > 0u) {
            jetty.submit(false);
        }
    }
    (void)prof_wqes_sent;
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaLaunchEnd, kDispatchUrmaExperts, prof_wqes_sent, 0u);
}

__aicore__ inline void aiv1_reset_dispatch_bank(
    __gm__ uint8_t* buffer,
    Aiv1State& st,
    const urma::JettyView<kWs.config.num_ranks, kCombineWqeRows + 1u>& jetty,
    uint32_t core_idx,
    int64_t* prof_raw = nullptr) {
    if (!st.disp_reset_pending) {
        return;
    }
    st.disp_reset_pending = 0u;
    constexpr auto& kConfig = kWs.config;
    const uint32_t reset_bank = (st.disp_bank + kDispatchNumBanks - 1u) % kDispatchNumBanks;
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispResetBankBegin, reset_bank, 0u, 0u);
    auto* sent_u64 = kUbDispatchSentinel.ptr();
    #pragma unroll
    for (uint32_t i = 0; i < kDataBlockBytes / sizeof(uint64_t); ++i) {
        sent_u64[i] = kCombineSentinelU64;
    }
    asc_sync_data_barrier(DSB_UB);
    constexpr uint32_t kMaxBurstRows = 65535u / kDispatchNumChunks;
    for (uint32_t src_rank = core_idx; src_rank < kConfig.num_ranks; src_rank += kNumAICores) {
        if (!jetty.has_peer(src_rank)) {
            continue;
        }
        const uint64_t rank_base =
            (static_cast<uint64_t>(reset_bank) * kConfig.num_ranks + src_rank) * kConfig.num_max_tokens_per_rank;
        for (uint32_t tok = 0; tok < kConfig.num_max_tokens_per_rank; tok += kMaxBurstRows) {
            const uint32_t rows = s4_min(kConfig.num_max_tokens_per_rank - tok, kMaxBurstRows);
            const auto dst = kWs.dispatch_urma_recv.get_ptr(buffer, (rank_base + tok) * kDispatchRowBytes) +
                             (kDispatchSentinelChunkBytes - kDataBlockBytes);
            asc_copy_ub2gm_align(
                dst, kUbDispatchSentinel.ptr<uint8_t>(),
                static_cast<uint16_t>(rows * kDispatchNumChunks), kDataBlockBytes,
                asc_store_l2_cache_mode::NOTALLOC_CLEAN, kDispatchSentinelChunkBytes, 0);
        }
    }
    TL_S4_PROF_SYNC_MTE3(prof_raw);
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispResetBankEnd, reset_bank, 0u, 0u);
}
#endif

__aicore__ inline void aiv1_init(
    __gm__ uint8_t* buffer,
    __gm__ int64_t* offsets,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t core_idx
#if TL_S4_COMBINE_URMA
    , uint32_t rank_idx,
    int64_t urma_channels_addr
#elif TL_S4_OPT_META_URMA
    , uint32_t rank_idx
#endif
    , int64_t* prof_raw = nullptr
) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    const uint64_t current_epoch = kSentinel ? (asc_load_dev(&kWs.retired.get_ptr(buffer)->epoch) + 1ull) : 0ull;
    st.active_bank = kSentinel ? (current_epoch & 1ull) : 0ull;
    st.current_epoch = current_epoch;
    st.prev_tokens = kSentinel ? static_cast<uint32_t>(asc_load_dev(&kWs.retired.get_ptr(buffer)->prev_tokens)) : 0u;
#if TL_S4_DISPATCH_URMA
    st.disp_bank = static_cast<uint32_t>(current_epoch % kDispatchNumBanks);
    st.disp_reset_pending = (current_epoch > 1ull) ? 1u : 0u;
#endif
    st.e0_pending_mask = 0u;
    if constexpr (kOptStreamE0) {
        if (core_idx < kConfig.num_ranks) {
            st.e0_pending_mask |= 1u;
        }
        if (core_idx + kNumAICores < kConfig.num_ranks) {
            st.e0_pending_mask |= 2u;
        }
    }
    st.e0_stream_done = kOptStreamE0 ? 0u : 1u;
    st.e0_pull_synced = kOptStreamE0 ? 0u : 1u;
    st.num_routed_m_blocks = 0;
    st.metadata_ready = 0;
    st.num_shared_m_blocks = kHasSharedExperts ? cdiv(num_tokens, BLOCK_M) : 0;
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
    st.epi.l1_ub_stage = 0;
    reset_cursor(st.push.expert);
    st.push.stage_idx = 0;
    st.push.pool_block_idx = 0;
    st.push.m_idx_in_block = core_idx;
    st.push.valid_m = 0;
    reset_reduce(st.reduce, kCanAiv0StaticPreReduce ? (kNumAICores + core_idx) : (2 * core_idx + 1), num_tokens);

    if constexpr (kHasRMSNorm) {
        notify<PIPE_V, PIPE_MTE2, kNumReduceStages>(kReduceInputsEmpty);
        notify<PIPE_MTE3, PIPE_V>(kOutputRowEmpty);
    } else if constexpr (!kLowLatency) {
        notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
    }
    notify_intra<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
    notify_intra<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    if constexpr (!kSGLangSharedExpert) {
        notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    }
    notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    for (uint32_t i = 0; i < kUbProgressDelta.shape_n; ++i) {
        kUbProgressDelta.ptr()[i] = (i == 0) ? 1u : 0u;
    }
    if constexpr (kLowLatency && !kSentinel) {
        kUbReadySentinel.ptr()[0] = ~uint64_t{0};
        for (uint32_t i = 1; i < kUbReadySentinel.shape_n; ++i) {
            kUbReadySentinel.ptr()[i] = 0;
        }
    }
    asc_sync_data_barrier(DSB_UB);
    copy_gm_to_ub(kUbOffsets.ptr<uint8_t>(), reinterpret_cast<__gm__ uint8_t*>(offsets),
                  1, kConfig.num_ranks * sizeof(int64_t), kConfig.num_ranks * sizeof(int64_t));
    notify<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
#if TL_S4_COMBINE_URMA
    {
        auto* jetty_state = reinterpret_cast<__ubuf__ Aiv1JettyState*>(static_cast<uintptr_t>(kUbJettyStateAddr));
        auto* wqe_stages = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kUbWqeAddr));
        const auto jetty_cache_gm =
            kWs.urma_jetty_cache.get_ptr(buffer, static_cast<uint64_t>(core_idx) * kJettyCacheBytesPerCore);
        st.urma.batch_rows = num_tokens > 256u ? 32u : kCombineWqeRows;
        st.urma.overlap_rows = num_tokens <= 128u ? 1u : (num_tokens <= 256u ? 4u : 16u);
        urma::JettyView<kConfig.num_ranks, kCombineWqeRows + 1u> jetty{jetty_state, wqe_stages, st.urma, rank_idx};
        jetty.init(reinterpret_cast<__gm__ void*>(static_cast<uint64_t>(urma_channels_addr)), core_idx, jetty_cache_gm);
        wait<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1InitDone, core_idx, 0u, 0u);
#if TL_S4_OPT_META_URMA
        aiv1_send_meta_urma(buffer, st, jetty, rank_idx, core_idx);
#endif
#if TL_S4_DISPATCH_URMA
        aiv1_launch_dispatch_urma(buffer, st, jetty, num_tokens, rank_idx, core_idx, prof_raw);
#endif
    }
#else
    wait<PIPE_MTE2, PIPE_S>(kPeerOffsetsFull);
    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1InitDone, core_idx, 0u, 0u);
#if TL_S4_OPT_META_URMA
    aiv1_send_meta_intranode_only(buffer, st, rank_idx, core_idx);
#endif
#endif
    trace_stamp(buffer, core_idx, 9);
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
    bool routed_push_submitted,
    int64_t* prof_raw = nullptr) {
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
    if constexpr (kLowLatency && !kEarlySharedL2) {
        const uint32_t first_wave_target =
            st.metadata_ready ? s4_min(kNumFirstWaveBlocks, st.num_routed_m_blocks) : kNumFirstWaveBlocks;
        const bool shared_l1_needs_credit =
            (st.num_shared_m_blocks * kConfig.get_num_shared_linear1_n_blocks() > kNumAICores) &&
            (asc_load_dev(kWs.progress.num_issued_gemms.get_ptr(buffer, core_idx)) > epi.num_completed_gemms);
        const bool hold_shared_l1 = kOptStreamE0
            ? (st.e0_stream_done == 0u)
            : (st.pull.pool_block_idx < first_wave_target);
        if ((epi.phase == BlockPhase::kSharedLinear1 && !shared_l1_needs_credit && hold_shared_l1) ||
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
        if constexpr (kOptDispPrio && kLowLatency) {
            const bool disp_pending =
                (kOptStreamE0 && st.e0_pull_synced == 0u) ||
                (st.metadata_ready == 0) ||
                (st.pull.pool_block_idx < st.num_routed_m_blocks &&
                 st.pull.pool_block_idx < kConfig.get_num_ring_blocks());
            if (!is_shared && disp_pending &&
                (asc_load_dev(num_issued_gemms_ptr) - epi.num_completed_gemms) < kNumEpilogueStages) {
                return 0;
            }
        }
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1EpiWaitL2Begin, is_shared ? 1u : 0u, pool_block_idx, 0u);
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
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1EpiWaitL2End, is_shared ? 1u : 0u, pool_block_idx, 0u);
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
    const uint32_t chunk_idx = epi.m_idx_in_block / STORE_BLOCK_M;
    const uint32_t stage_m_begin = chunk_idx * STORE_BLOCK_M;
    const uint32_t stage_valid_m = s4_min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);
    const uint32_t ub_stage = epi.l1_ub_stage;

    const bool load_route_weights = (!is_shared) && (!kSGLangSharedExpert);
    if (load_route_weights) {
        const auto route_weights =
            kWs.routed.topk_weights.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M + stage_m_begin);
        wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
        copy_gm_to_ub(kUbRouteWeights.ptr(), route_weights, 1, stage_valid_m,
                      stage_valid_m * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_V>(kTopkFull);
    }
    wait_intra<PIPE_V, 1>(kLinear1Full, ub_stage);
    if (load_route_weights) {
        wait<PIPE_MTE2, PIPE_V>(kTopkFull);
    }

    epi_meta[0] = is_shared ? 1 : 0;
    epi_meta[1] = static_cast<int32_t>(ub_stage);
    epi_meta[2] = static_cast<int32_t>(stage_valid_m);
    epi_meta[3] = static_cast<int32_t>(pool_block_idx);
    epi_meta[4] = static_cast<int32_t>(epi.task_idx % num_n_blocks);
    epi_meta[5] = static_cast<int32_t>(num_n_blocks);
    epi_meta[6] = static_cast<int32_t>(stage_m_begin);
    return 1;
}

__aicore__ inline int32_t aiv1_poll_epilogue(
    __gm__ uint8_t* buffer,
    int64_t* st_raw,
    uint32_t num_tokens,
    uint32_t rank_idx,
    uint32_t core_idx,
    int32_t* epi_meta,
    int64_t* prof_raw = nullptr) {
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    return aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, epi_meta, !kLowLatency, prof_raw);
}

__aicore__ inline void aiv1_finish_epilogue_stage(
    __gm__ uint8_t* buffer,
    int64_t* st_raw,
    uint32_t core_idx,
    int32_t is_shared,
    int32_t ub_stage,
    int32_t stage_valid_m,
    int32_t pool_block_idx,
    int32_t n_block_idx,
    int32_t num_n_blocks,
    int32_t stage_m_begin) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    auto& epi = st.epi;

    epi.m_idx_in_block += static_cast<uint32_t>(stage_valid_m);
    epi.l1_ub_stage = static_cast<uint32_t>(ub_stage) ^ 1u;
    if (!is_shared && !kSGLangSharedExpert) {
        notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    }
    notify<PIPE_V, PIPE_MTE3>(kQuantFull);
    wait<PIPE_V, PIPE_MTE3>(kQuantFull);

    const uint64_t output_m_idx =
        static_cast<uint64_t>(is_shared ? static_cast<uint32_t>(pool_block_idx)
                                        : kConfig.get_ring_block_idx(static_cast<uint32_t>(pool_block_idx))) *
        BLOCK_M;
    const auto dst_layout = is_shared ? kWs.shared_l2_acts : kWs.routed.l2_acts;
    const uint32_t num_cols = static_cast<uint32_t>(num_n_blocks) * (BLOCK_N / 2);
    const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;
    const auto dst = dst_layout.data.get_ptr(
        buffer, (output_m_idx + static_cast<uint32_t>(stage_m_begin)) * num_cols + static_cast<uint32_t>(n_block_idx) * (BLOCK_N / 2));
    const auto dst_sf = dst_layout.sf.get_ptr(
        buffer, output_m_idx * num_sf_pairs + static_cast<uint32_t>(n_block_idx) * kAiv1NumOutputSFPairs * BLOCK_M + static_cast<uint32_t>(stage_m_begin));

    copy_ub_to_gm(
        dst,
        ub_ptr<uint8_t>(STORE_BLOCK_M, BLOCK_N / 2, kUbAccum[ub_stage].addr).ptr(),
        static_cast<uint32_t>(stage_valid_m),
        BLOCK_N / 2,
        num_cols,
        kWriteThroughShare);
    copy_ub_to_gm(
        dst_sf,
        kUbOutputSF[ub_stage].ptr(),
        kAiv1NumOutputSFPairs,
        static_cast<uint32_t>(stage_valid_m),
        BLOCK_M * sizeof(int16_t),
        kWriteThroughShare,
        STORE_BLOCK_M * sizeof(int16_t));
    notify_intra<PIPE_MTE3, 1>(kLinear1Empty, static_cast<uint32_t>(ub_stage));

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

__aicore__ constexpr bool dispatch_pair_room(uint32_t row, uint32_t valid_m, uint32_t row_stride, uint32_t stage, uint32_t stages) {
    return row < valid_m && valid_m - row > row_stride && stage + 1u < stages;
}

__aicore__ constexpr bool dispatch_pair_same_peer(uint32_t next, uint32_t peer_begin, uint32_t peer_end) {
    return peer_begin <= next && next < peer_end;
}

__aicore__ constexpr uint32_t dispatch_pair_stride(uint32_t first, uint32_t second, uint32_t row_stride) {
    return second > first && second - first <= row_stride ? second - first : 0u;
}

__aicore__ inline bool aiv1_advance_stream_e0(
    __gm__ uint8_t* buffer, Aiv1State& st, uint32_t rank_idx, uint32_t core_idx, int64_t* prof_raw = nullptr) {
    if constexpr (!kOptStreamE0) {
        (void)buffer; (void)st; (void)rank_idx; (void)core_idx; (void)prof_raw;
        return false;
    } else {
        constexpr auto& kConfig = kWs.config;
        constexpr uint32_t kExpertsPerRank = kConfig.num_experts / kConfig.num_ranks;
        constexpr uint32_t sf_bytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
        bool made_progress = false;

        if (st.e0_stream_done == 0u) {
            auto* e0_cursor_ptr = kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, kStreamE0CursorIdx);
            auto* e0_done_ptr = kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, kStreamE0DoneIdx);
            const uint64_t meta_bank_cnt_off = st.active_bank * kNumMaxExperts;
            const uint64_t meta_bank_rec_off = st.active_bank * kWs.fast_bank_elems;

            for (uint32_t j = 0u; j < 2u; ++j) {
                if ((st.e0_pending_mask & (1u << j)) == 0u) {
                    continue;
                }
                const uint32_t src_rank_idx = core_idx + j * kNumAICores;
                const auto recv_count_ptr = kWs.expert_recv_count.get_ptr(
                    buffer, meta_bank_cnt_off + kConfig.get_expert_recv_idx(src_rank_idx, 0u));
                const uint32_t packed = asc_load_dev(recv_count_ptr);
                if (packed == 0u) {
                    continue;
                }
                made_progress = true;
                st.e0_pending_mask &= ~(1u << j);
                asc_store_dev(recv_count_ptr, uint32_t{0});
                const uint32_t cnt = packed & kCountValueMask;
                asc_store_dev(kWs.expert_recv_stats.get_ptr(buffer, src_rank_idx * kExpertsPerRank), cnt);
                if (cnt == 0u) {
                    continue;
                }
                const uint32_t base_m = asc_atomic_add(e0_cursor_ptr, cnt);
                const auto remote_base = sym_map(buffer, src_rank_idx, kUbOffsets.ptr());
#if TL_S4_DISPATCH_URMA
                const auto* disp_jetty_state =
                    reinterpret_cast<__ubuf__ Aiv1JettyState*>(static_cast<uintptr_t>(kUbJettyStateAddr));
                const bool use_dispatch_urma = (disp_jetty_state->peers[src_rank_idx].size != 0u);
#else
                constexpr bool use_dispatch_urma = false;
#endif
                for (uint32_t slot = 0u; slot < cnt; ++slot) {
                    const uint32_t stage_idx = st.pull.stage_idx;
                    st.pull.stage_idx = (stage_idx + 1u == kNumPullStages) ? 0u : (stage_idx + 1u);
                    wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
                    const auto metadata_ptr = kWs.fast_src_metadata.get_ptr(
                        buffer, meta_bank_rec_off + kConfig.get_src_metadata_idx(0u, src_rank_idx, slot, kConfig.fast_slots));
                    uint64_t token_metadata = 0ull;
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispWaitMetaBegin, 0u, src_rank_idx, slot);
                    wait_until([&]() __aicore__ {
                        if (((token_metadata = asc_load_dev(metadata_ptr)) & kRecordArrivalBit) != 0ull) {
                            return true;
                        }
                        backoff(16u);
                        return false;
                    }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispWaitMetaEnd, 0u, src_rank_idx, slot);
                    asc_store_dev(metadata_ptr, uint64_t{0});
                    token_metadata &= ~uint64_t{kRecordArrivalBit};

                    const uint32_t tidx = static_cast<uint32_t>(token_metadata);
                    const uint32_t src_token_idx = tidx / kConfig.num_topk;
                    const uint64_t combine_m_idx = kConfig.get_combine_m_idx(tidx % kConfig.num_topk, src_token_idx);
                    const uint64_t row = static_cast<uint64_t>(base_m) + slot;

                    if constexpr (kSimPullDelayCycles != 0) {
                        if (src_rank_idx != rank_idx) {
                            backoff(kSimPullDelayCycles);
                        }
                    }
#if TL_S4_DISPATCH_URMA
                    if (use_dispatch_urma) {
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadBegin, src_rank_idx, src_token_idx, 0u);
                        const auto pkt_gm = kWs.dispatch_urma_recv.get_ptr(
                            buffer,
                            ((static_cast<uint64_t>(st.disp_bank) * kConfig.num_ranks + src_rank_idx) *
                                 kConfig.num_max_tokens_per_rank +
                             src_token_idx) *
                                kDispatchRowBytes);
                        auto* pkt_ub = kUbDispatchPack[stage_idx].ptr();
                        copy_gm_to_ub(pkt_ub, pkt_gm, 1, kDispatchRowBytes, kDispatchRowBytes,
                                      asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                        wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                        const auto pkt_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(pkt_ub);
                        constexpr uint32_t kU64PerChunk = kDispatchSentinelChunkBytes / sizeof(uint64_t);
                        uint64_t pending_chunks = 0ull;
                        #pragma unroll
                        for (uint32_t c = 0; c < kDispatchNumChunks; ++c) {
                            if (pkt_u64[c * kU64PerChunk + (kU64PerChunk - 1u)] == kCombineSentinelU64) {
                                pending_chunks |= uint64_t{1} << c;
                            }
                        }
                        if (pending_chunks != 0ull) {
                            constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                            auto* probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(pkt_ub);
                            const auto tail_gm = pkt_gm + (kDispatchSentinelChunkBytes - kDataBlockBytes);
                            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaWaitSentBegin, src_rank_idx, src_token_idx, 0u);
                            wait_until([&]() __aicore__ {
                                backoff(16u);
                                asc_copy_gm2ub_align(
                                    pkt_ub, tail_gm, kDispatchNumChunks, kDataBlockBytes, 0, 0, false,
                                    asc_load_l2_cache_mode::NOTALLOC_KEEP, kDispatchSentinelChunkBytes, kDataBlockBytes);
                                notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                                wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                                for (uint64_t m = pending_chunks; m != 0ull; m &= m - 1ull) {
                                    const uint32_t c = static_cast<uint32_t>(asc_ffz(~m));
                                    if (probe_u64[c * kU64PerBlock + (kU64PerBlock - 1u)] != kCombineSentinelU64) {
                                        pending_chunks &= ~(uint64_t{1} << c);
                                    }
                                }
                                return pending_chunks == 0ull;
                            }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaWaitSentEnd, src_rank_idx, src_token_idx, 0u);
                            copy_gm_to_ub(pkt_ub, pkt_gm, 1, kDispatchRowBytes, kDispatchRowBytes,
                                          asc_load_l2_cache_mode::NOTALLOC_KEEP);
                            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                        }
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadEnd, src_rank_idx, src_token_idx, 0u);
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmBegin, 0u, 1u, 1u);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.data.get_ptr(buffer, row * kConfig.hidden),
                            pkt_ub, 1, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.sf.get_ptr(buffer, row * kConfig.num_input_sf_pairs),
                            reinterpret_cast<__ubuf__ int16_t*>(pkt_ub + kConfig.hidden),
                            1, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                        notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
                        TL_S4_PROF_SYNC_MTE3(prof_raw);
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmEnd, 0u, 1u, 1u);
                    } else
#endif
                    {
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispGm2UbBegin, src_rank_idx, src_token_idx, 1u);
                        copy_gm_to_ub(
                            kUbPullToken[stage_idx].ptr(),
                            kWs.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden),
                            1, kConfig.hidden, kConfig.hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        copy_gm_to_ub(
                            kUbPullSF[stage_idx].ptr(),
                            kWs.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                            1, kConfig.num_input_sf_pairs, sf_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                        notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                        TL_S4_PROF_SYNC_MTE2(prof_raw);
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispGm2UbEnd, src_rank_idx, src_token_idx, 1u);
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmBegin, 0u, 1u, 0u);
                        wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.data.get_ptr(buffer, row * kConfig.hidden),
                            kUbPullToken[stage_idx].ptr(), 1, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                        copy_ub_to_gm(
                            kWs.routed.l1_acts.sf.get_ptr(buffer, row * kConfig.num_input_sf_pairs),
                            kUbPullSF[stage_idx].ptr(), 1, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                        notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
                        TL_S4_PROF_SYNC_MTE3(prof_raw);
                        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmEnd, 0u, 1u, 0u);
                    }
                    if constexpr (!kSGLangSharedExpert) {
                        asc_store_dev(kWs.routed.topk_weights.get_ptr<uint32_t>(buffer, row), static_cast<uint32_t>(token_metadata >> 32));
                    }
                    asc_store_dev(kWs.routed.src_metadata.get_ptr(buffer, row), static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
                }
            }

            if (st.e0_pending_mask == 0u) {
                made_progress = true;
                st.e0_stream_done = 1u;
                notify<PIPE_MTE3, PIPE_S>(kCommDone);
                wait<PIPE_MTE3, PIPE_S>(kCommDone);
                asc_sync_data_barrier(DSB_DDR);
                const uint32_t prev_done = asc_atomic_add(e0_done_ptr, 1u);
                if (prev_done + 1u == kNumAICores) {
                    const uint32_t total_e0 = asc_load_dev(e0_cursor_ptr);
                    const uint32_t num_e0_blks = kConfig.get_routed_m_blocks(total_e0);
                    asc_store_dev(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u), total_e0);
                    for (uint32_t b = 0u; b < num_e0_blks; ++b) {
                        asc_store_dev(
                            kWs.progress.blocks.get_ptr(
                                buffer, kConfig.get_progress_idx(kDispatched, st.num_shared_m_blocks + b, 0u, kWs.num_max_progress_blocks)),
                            kNumAICores);
                    }
                    asc_sync_data_barrier(DSB_DDR);
                    asc_store_dev(kWs.progress.metadata_ready.get_ptr(buffer, 0u), kMetadataPrefixesReady);
                    asc_sync_data_barrier(DSB_DDR);
                    asc_atomic_add(kWs.routed_m_block_count.get_ptr(buffer), kCountArrivalBit + num_e0_blks);
                    trace_stamp(buffer, core_idx, 10);
                }
            }
        }

        if (st.e0_stream_done != 0u && st.e0_pull_synced == 0u) {
            if (asc_load_dev(kWs.progress.metadata_ready.get_ptr(buffer, 0u)) != 0u) {
                made_progress = true;
                asc_sync_data_barrier(DSB_DDR);
                const uint32_t total_e0 =
                    asc_load_dev(kWs.expert_src_m_end.get_ptr(buffer, kConfig.num_ranks - 1u)) & kCountValueMask;
                const uint32_t num_e0_blks = kConfig.get_routed_m_blocks(total_e0);
                st.pull.expert.local_expert_idx = 0u;
                st.pull.expert.num_expert_tokens = total_e0;
                st.pull.expert.num_expert_m_blocks = num_e0_blks;
                st.pull.expert.pool_block_end = num_e0_blks;
                st.pull.pool_block_idx = num_e0_blks;
                st.pull.m_idx_in_block = core_idx;
                st.e0_pull_synced = 1u;
            }
        }
        return made_progress;
    }
}

__aicore__ inline void aiv1_advance_dispatch_pull(
    __gm__ uint8_t* buffer, Aiv1State& st, uint32_t rank_idx, uint32_t core_idx, int64_t* prof_raw = nullptr) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kNumFirstWaveBlocks = cdiv(kNumAICores, kConfig.get_num_linear1_n_blocks());
    auto& pull = st.pull;
#if TL_S4_OPT_DISP
    while (true) {
        if (st.metadata_ready != 0 && pull.pool_block_idx >= st.num_routed_m_blocks) {
            return;
        }
#endif
    constexpr uint32_t kCoopBlocks =
        (kOptCoopDispBlks > 0u && kOptCoopDispBlks < kNumFirstWaveBlocks) ? kOptCoopDispBlks : kNumFirstWaveBlocks;
    const bool is_coop_blk = kLowLatency && (kOptCoopDispAiv0 > 0u) && (pull.pool_block_idx < kCoopBlocks);
    const uint32_t row_stride = is_coop_blk ? (kNumAICores + kOptCoopDispAiv0) : kNumAICores;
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
        }
        pull.src_m_step = row_stride * pull.src_m_stride % pull.expert.num_expert_tokens;
        pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + core_idx) * pull.src_m_stride % pull.expert.num_expert_tokens;
        if (pull.src_rank_idx != 0 && pull.src_m_idx < pull.src_m_end[pull.src_rank_idx - 1]) {
            pull.src_rank_idx = 0;
        }
    }

    const auto consume_src_row = [&]() __aicore__ {
        pull.src_m_idx += pull.src_m_step;
        if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
            pull.src_m_idx -= pull.expert.num_expert_tokens;
            pull.src_rank_idx = 0;
        }
    };

    constexpr uint32_t kPullRowsPerCall = kLowLatency ? cdiv(BLOCK_M, kNumAICores) : kNumCommRowsPerStep;
    constexpr uint32_t sf_bytes = kConfig.num_input_sf_pairs * sizeof(int16_t);
#if TL_S4_OPT_DISP
    struct DeferredRoute {
        uint64_t dst;
        uint64_t meta;
        uint32_t src_rank;
    };
    DeferredRoute deferred[kPullRowsPerCall];
    uint32_t num_deferred = 0;
#endif
    if constexpr (kOptDispPipe && kLowLatency) {
        struct PipeRow {
            uint64_t pool_m_idx;
            uint64_t ring_m_idx;
            uint64_t token_metadata;
            uint32_t src_rank_idx;
            uint32_t src_token_idx;
            uint8_t is_urma;
        };
        PipeRow pipe_rows[kPullRowsPerCall];
        const uint32_t n_rows = (pull.m_idx_in_block < pull.valid_m)
            ? s4_min(kPullRowsPerCall, cdiv(pull.valid_m - pull.m_idx_in_block, row_stride))
            : 0u;
        const uint32_t base_stage = pull.stage_idx;
        uint32_t issue_i = 0u;
        const auto issue_row = [&](uint32_t q) __aicore__ {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += row_stride;
            const uint32_t s = (base_stage + q) % kNumPullStages;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
            while (pull.src_m_idx >= pull.src_m_end[pull.src_rank_idx]) {
                ++pull.src_rank_idx;
            }
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t peer_begin = src_rank_idx == 0 ? 0u : pull.src_m_end[src_rank_idx - 1];
            const uint32_t src_slot_idx = pull.src_m_idx - peer_begin;
            consume_src_row();

            uint64_t token_metadata = 0ull;
#if TL_S4_OPT_META_URMA
            if constexpr (kOptMetaUrma) {
                auto* slot_ptr = kWs.meta_urma_recv.get_ptr(
                    buffer, (st.active_bank * kConfig.num_ranks + src_rank_idx) * static_cast<uint64_t>(kWs.meta_slot_bytes));
                const uint32_t off_word = asc_load_dev(
                    reinterpret_cast<__gm__ uint32_t*>(slot_ptr + 32u + (pull.expert.local_expert_idx >> 1) * 4u));
                const uint32_t exp_off = (off_word >> ((pull.expert.local_expert_idx & 1u) * 16u)) & 0xFFFFu;
                token_metadata = asc_load_dev(
                    reinterpret_cast<__gm__ uint64_t*>(slot_ptr + meta_record_byte_offset(exp_off + src_slot_idx)));
            } else
#endif
            {
                const uint64_t meta_bank_offset = st.active_bank * kWs.fast_bank_elems;
                const auto metadata_ptr = kWs.fast_src_metadata.get_ptr(
                    buffer, meta_bank_offset + kConfig.get_src_metadata_idx(
                                pull.expert.local_expert_idx, src_rank_idx, src_slot_idx, kConfig.fast_slots));
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispWaitMetaBegin,
                              src_rank_idx, pull.expert.local_expert_idx, 0u);
                wait_until([&]() __aicore__ {
                    if (((token_metadata = asc_load_dev(metadata_ptr)) & kRecordArrivalBit) != 0) {
                        return true;
                    }
#if TL_S4_OPT_DISP
                    backoff(pull.pool_block_idx < kNumFirstWaveBlocks ? 16u : 64u);
#else
                    backoff();
#endif
                    return false;
                }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                asc_store_dev(metadata_ptr, uint64_t{0});
                token_metadata &= ~uint64_t{kRecordArrivalBit};
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispWaitMetaEnd,
                              src_rank_idx, pull.expert.local_expert_idx, 0u);
            }
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispMetaObserved,
                          src_rank_idx, pull.expert.local_expert_idx, token_topk_idx);
            const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;
#if TL_S4_DISPATCH_URMA
            const auto* disp_jetty_state =
                reinterpret_cast<__ubuf__ Aiv1JettyState*>(static_cast<uintptr_t>(kUbJettyStateAddr));
            const bool use_dispatch_urma =
                (kDispatchUrmaExperts == 0u || pull.expert.local_expert_idx < kDispatchUrmaExperts) &&
                (disp_jetty_state->peers[src_rank_idx].size != 0u);
#else
            constexpr bool use_dispatch_urma = false;
#endif
            pipe_rows[q] = {pool_m_idx, ring_m_idx, token_metadata, src_rank_idx, src_token_idx,
                            static_cast<uint8_t>(use_dispatch_urma ? 1u : 0u)};
            if constexpr (kSimPullDelayCycles != 0) {
                if (src_rank_idx != rank_idx) {
                    backoff(kSimPullDelayCycles);
                }
            }
            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, s);
#if TL_S4_DISPATCH_URMA
            if (use_dispatch_urma) {
                const auto pkt_gm = kWs.dispatch_urma_recv.get_ptr(
                    buffer,
                    ((static_cast<uint64_t>(st.disp_bank) * kConfig.num_ranks + src_rank_idx) *
                         kConfig.num_max_tokens_per_rank +
                     src_token_idx) *
                        kDispatchRowBytes);
                copy_gm_to_ub(kUbDispatchPack[s].ptr(), pkt_gm, 1, kDispatchRowBytes, kDispatchRowBytes,
                              asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
            } else
#endif
            {
                const auto remote_base = sym_map(buffer, src_rank_idx, kUbOffsets.ptr());
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispGm2UbBegin,
                              src_rank_idx, pull.expert.local_expert_idx, 1u);
                copy_gm_to_ub(
                    kUbPullToken[s].ptr(),
                    kWs.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden),
                    1, kConfig.hidden, kConfig.hidden, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                copy_gm_to_ub(
                    kUbPullSF[s].ptr(),
                    kWs.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                    1, kConfig.num_input_sf_pairs, sf_bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, s);
                TL_S4_PROF_SYNC_MTE2(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispGm2UbEnd,
                              src_rank_idx, pull.expert.local_expert_idx, 1u);
            }
        };

        for (uint32_t comp_i = 0u; comp_i < n_rows; ++comp_i) {
            while (issue_i < n_rows && issue_i < comp_i + 2u) {
                issue_row(issue_i++);
            }
            const auto& r = pipe_rows[comp_i];
            const uint32_t s = (base_stage + comp_i) % kNumPullStages;
#if TL_S4_DISPATCH_URMA
            if (r.is_urma != 0u) {
                const auto pkt_gm = kWs.dispatch_urma_recv.get_ptr(
                    buffer,
                    ((static_cast<uint64_t>(st.disp_bank) * kConfig.num_ranks + r.src_rank_idx) *
                         kConfig.num_max_tokens_per_rank +
                     r.src_token_idx) *
                        kDispatchRowBytes);
                auto* pkt_ub = kUbDispatchPack[s].ptr();
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadBegin,
                              r.src_rank_idx, pull.expert.local_expert_idx, 0u);
                wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
                const auto pkt_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(pkt_ub);
                constexpr uint32_t kU64PerChunk = kDispatchSentinelChunkBytes / sizeof(uint64_t);
                uint64_t pending_chunks = 0ull;
                #pragma unroll
                for (uint32_t c = 0; c < kDispatchNumChunks; ++c) {
                    if (pkt_u64[c * kU64PerChunk + (kU64PerChunk - 1u)] == kCombineSentinelU64) {
                        pending_chunks |= uint64_t{1} << c;
                    }
                }
                if (pending_chunks != 0ull) {
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadEnd,
                                  r.src_rank_idx, pull.expert.local_expert_idx, 1u);
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaWaitSentBegin,
                                  r.src_rank_idx, pull.expert.local_expert_idx, 0u);
                    constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                    auto* probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(pkt_ub);
                    const auto tail_gm = pkt_gm + (kDispatchSentinelChunkBytes - kDataBlockBytes);
                    wait_until([&]() __aicore__ {
                        backoff(16u);
                        asc_copy_gm2ub_align(
                            pkt_ub, tail_gm, kDispatchNumChunks, kDataBlockBytes, 0, 0, false,
                            asc_load_l2_cache_mode::NOTALLOC_KEEP, kDispatchSentinelChunkBytes, kDataBlockBytes);
                        notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
                        wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe, s);
                        for (uint64_t m = pending_chunks; m != 0ull; m &= m - 1ull) {
                            const uint32_t c = static_cast<uint32_t>(asc_ffz(~m));
                            if (probe_u64[c * kU64PerBlock + (kU64PerBlock - 1u)] != kCombineSentinelU64) {
                                pending_chunks &= ~(uint64_t{1} << c);
                            }
                        }
                        return pending_chunks == 0ull;
                    }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                    copy_gm_to_ub(pkt_ub, pkt_gm, 1, kDispatchRowBytes, kDispatchRowBytes,
                                  asc_load_l2_cache_mode::NOTALLOC_KEEP);
                    notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, s);
                    wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, s);
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaWaitSentEnd,
                                  r.src_rank_idx, pull.expert.local_expert_idx, 0u);
                } else {
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadEnd,
                                  r.src_rank_idx, pull.expert.local_expert_idx, 0u);
                }
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmBegin,
                              r.src_rank_idx, pull.pool_block_idx, 1u);
                copy_ub_to_gm(
                    kWs.routed.l1_acts.data.get_ptr(buffer, r.ring_m_idx * kConfig.hidden),
                    pkt_ub, 1, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                copy_ub_to_gm(
                    kWs.routed.l1_acts.sf.get_ptr(buffer, r.ring_m_idx * kConfig.num_input_sf_pairs),
                    reinterpret_cast<__ubuf__ int16_t*>(pkt_ub + kConfig.hidden),
                    1, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, s);
                TL_S4_PROF_SYNC_MTE3(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmEnd,
                              r.src_rank_idx, pull.pool_block_idx, 1u);
            } else
#endif
            {
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmBegin,
                              r.src_rank_idx, pull.pool_block_idx, 1u);
                wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, s);
                copy_ub_to_gm(
                    kWs.routed.l1_acts.data.get_ptr(buffer, r.ring_m_idx * kConfig.hidden),
                    kUbPullToken[s].ptr(), 1, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
                copy_ub_to_gm(
                    kWs.routed.l1_acts.sf.get_ptr(buffer, r.ring_m_idx * kConfig.num_input_sf_pairs),
                    kUbPullSF[s].ptr(), 1, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
                notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, s);
                TL_S4_PROF_SYNC_MTE3(prof_raw);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmEnd,
                              r.src_rank_idx, pull.pool_block_idx, 1u);
            }
#if TL_S4_OPT_DISP
            deferred[num_deferred++] = {r.pool_m_idx, r.token_metadata, r.src_rank_idx};
#else
            const uint32_t tidx = static_cast<uint32_t>(r.token_metadata);
            const uint64_t combine_m_idx = kConfig.get_combine_m_idx(tidx % kConfig.num_topk, tidx / kConfig.num_topk);
            if constexpr (!kSGLangSharedExpert) {
                asc_store_dev(kWs.routed.topk_weights.get_ptr<uint32_t>(buffer, r.pool_m_idx),
                              static_cast<uint32_t>(r.token_metadata >> 32));
            }
            asc_store_dev(kWs.routed.src_metadata.get_ptr(buffer, r.pool_m_idx),
                          static_cast<uint32_t>(combine_m_idx) | (r.src_rank_idx << 24));
#endif
        }
        pull.stage_idx = (base_stage + n_rows) % kNumPullStages;
    } else
    for (uint32_t step_idx = 0; step_idx < kPullRowsPerCall && pull.m_idx_in_block < pull.valid_m; ++step_idx) {
        const uint32_t m_idx_in_block = pull.m_idx_in_block;
        pull.m_idx_in_block += row_stride;
        const uint32_t stage_idx = pull.stage_idx;
        const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
        const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
        while (pull.src_m_idx >= pull.src_m_end[pull.src_rank_idx]) {
            ++pull.src_rank_idx;
        }
        const uint32_t src_rank_idx = pull.src_rank_idx;
        const uint32_t peer_begin = src_rank_idx == 0 ? 0u : pull.src_m_end[src_rank_idx - 1];
        const uint32_t src_slot_idx = pull.src_m_idx - peer_begin;

        consume_src_row();
        const auto remote_base = sym_map(buffer, src_rank_idx, kUbOffsets.ptr());
#if TL_S4_DISPATCH_URMA
        const auto* disp_jetty_state = reinterpret_cast<__ubuf__ Aiv1JettyState*>(static_cast<uintptr_t>(kUbJettyStateAddr));
        const bool use_dispatch_urma =
            (kDispatchUrmaExperts == 0u || pull.expert.local_expert_idx < kDispatchUrmaExperts) &&
            (disp_jetty_state->peers[src_rank_idx].size != 0u);
#else
        constexpr bool use_dispatch_urma = false;
#endif

        wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
        uint64_t token_metadata = 0;
        uint64_t second_metadata = 0;
        uint32_t src_token_stride = 0;
        if constexpr (kLowLatency) {
#if TL_S4_OPT_META_URMA
            if constexpr (kOptMetaUrma) {
                auto* slot_ptr = kWs.meta_urma_recv.get_ptr(
                    buffer, (st.active_bank * kConfig.num_ranks + src_rank_idx) * static_cast<uint64_t>(kWs.meta_slot_bytes));
                const uint32_t off_word = asc_load_dev(
                    reinterpret_cast<__gm__ uint32_t*>(slot_ptr + 32u + (pull.expert.local_expert_idx >> 1) * 4u));
                const uint32_t exp_off = (off_word >> ((pull.expert.local_expert_idx & 1u) * 16u)) & 0xFFFFu;
                token_metadata = asc_load_dev(
                    reinterpret_cast<__gm__ uint64_t*>(slot_ptr + meta_record_byte_offset(exp_off + src_slot_idx)));
                if constexpr (kConfig.num_input_sf_pairs * sizeof(int16_t) % kAiv1UBAlign == 0) {
                    if (!is_coop_blk && !use_dispatch_urma &&
                        pull.pool_block_idx < kNumFirstWaveBlocks &&
                        dispatch_pair_room(m_idx_in_block, pull.valid_m, kNumAICores, stage_idx, kNumPullStages) &&
                        pull.src_m_step != 0 &&
                        dispatch_pair_same_peer(pull.src_m_idx, peer_begin, pull.src_m_end[src_rank_idx])) {
                        second_metadata = asc_load_dev(
                            reinterpret_cast<__gm__ uint64_t*>(
                                slot_ptr + meta_record_byte_offset(exp_off + (pull.src_m_idx - peer_begin))));
                        src_token_stride = dispatch_pair_stride(
                            static_cast<uint32_t>(token_metadata) / kConfig.num_topk,
                            static_cast<uint32_t>(second_metadata) / kConfig.num_topk,
                            kNumAICores);
                        if (src_token_stride != 0) {
                            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx + 1);
                            pull.src_rank_idx = src_rank_idx;
                            consume_src_row();
                            pull.m_idx_in_block += kNumAICores;
                            ++step_idx;
                        }
                    }
                }
            } else
#endif
            {
                const uint64_t meta_bank_offset = st.active_bank * kWs.fast_bank_elems;
                const auto metadata_ptr = kWs.fast_src_metadata.get_ptr(
                    buffer, meta_bank_offset + kConfig.get_src_metadata_idx(
                                pull.expert.local_expert_idx, src_rank_idx, src_slot_idx, kConfig.fast_slots));
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispWaitMetaBegin,
                              src_rank_idx, pull.expert.local_expert_idx, 0u);
                wait_until([&]() __aicore__ {
                    if (((token_metadata = asc_load_dev(metadata_ptr)) & kRecordArrivalBit) != 0) {
                        return true;
                    }
#if TL_S4_OPT_DISP
                    backoff(pull.pool_block_idx < kNumFirstWaveBlocks ? 16u : 64u);
#else
                    backoff();
#endif
                    return false;
                }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                asc_store_dev(metadata_ptr, uint64_t{0});
                token_metadata &= ~uint64_t{kRecordArrivalBit};
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispWaitMetaEnd,
                              src_rank_idx, pull.expert.local_expert_idx, 0u);

                if constexpr (kConfig.num_input_sf_pairs * sizeof(int16_t) % kAiv1UBAlign == 0) {
                    if (!is_coop_blk && !use_dispatch_urma &&
                        pull.pool_block_idx < kNumFirstWaveBlocks &&
                        dispatch_pair_room(m_idx_in_block, pull.valid_m, kNumAICores, stage_idx, kNumPullStages) &&
                        pull.src_m_step != 0 &&
                        dispatch_pair_same_peer(pull.src_m_idx, peer_begin, pull.src_m_end[src_rank_idx])) {
                        const auto second_ptr = kWs.fast_src_metadata.get_ptr(
                            buffer, meta_bank_offset + kConfig.get_src_metadata_idx(
                                        pull.expert.local_expert_idx, src_rank_idx, pull.src_m_idx - peer_begin,
                                        kConfig.fast_slots));
                        const uint64_t candidate = asc_load_dev(second_ptr);
                        if ((candidate & kRecordArrivalBit) != 0) {
                            second_metadata = candidate & ~uint64_t{kRecordArrivalBit};
                            src_token_stride = dispatch_pair_stride(
                                static_cast<uint32_t>(token_metadata) / kConfig.num_topk,
                                static_cast<uint32_t>(second_metadata) / kConfig.num_topk,
                                kNumAICores);
                            if (src_token_stride != 0) {
                                wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx + 1);
                                asc_store_dev(second_ptr, uint64_t{0});
                                pull.src_rank_idx = src_rank_idx;
                                consume_src_row();
                                pull.m_idx_in_block += kNumAICores;
                                ++step_idx;
                            }
                        }
                    }
                }
            }
        } else {
            token_metadata = asc_load_dev(kWs.src_token_metadata.get_ptr(
                buffer, kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx)));
        }
        const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispMetaObserved,
                      src_rank_idx, pull.expert.local_expert_idx, token_topk_idx);
        const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;
        const uint32_t rows = src_token_stride != 0 ? 2u : 1u;
        const uint32_t src_stride = rows == 2u ? src_token_stride : 1u;
        const uint32_t dst_stride = rows == 2u ? kNumAICores : 1u;
        pull.stage_idx = (stage_idx + rows) % kNumPullStages;

        if constexpr (kSimPullDelayCycles != 0) {
            if (src_rank_idx != rank_idx) {
                backoff(kSimPullDelayCycles);
            }
        }
#if TL_S4_DISPATCH_URMA
        if (use_dispatch_urma) {
            const auto pkt_gm = kWs.dispatch_urma_recv.get_ptr(
                buffer,
                ((static_cast<uint64_t>(st.disp_bank) * kConfig.num_ranks + src_rank_idx) *
                     kConfig.num_max_tokens_per_rank +
                 src_token_idx) *
                    kDispatchRowBytes);
            auto* pkt_ub = kUbDispatchPack[stage_idx].ptr();
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadBegin,
                          src_rank_idx, pull.expert.local_expert_idx, 0u);
            copy_gm_to_ub(pkt_ub, pkt_gm, 1, kDispatchRowBytes, kDispatchRowBytes,
                          asc_load_l2_cache_mode::NOTALLOC_KEEP);
            notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
            wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
            const auto pkt_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(pkt_ub);
            constexpr uint32_t kU64PerChunk = kDispatchSentinelChunkBytes / sizeof(uint64_t);
            uint64_t pending_chunks = 0ull;
            #pragma unroll
            for (uint32_t c = 0; c < kDispatchNumChunks; ++c) {
                if (pkt_u64[c * kU64PerChunk + (kU64PerChunk - 1u)] == kCombineSentinelU64) {
                    pending_chunks |= uint64_t{1} << c;
                }
            }
            if (pending_chunks != 0ull) {
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadEnd,
                              src_rank_idx, pull.expert.local_expert_idx, 1u);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaWaitSentBegin,
                              src_rank_idx, pull.expert.local_expert_idx, 0u);
                constexpr uint32_t kU64PerBlock = kDataBlockBytes / sizeof(uint64_t);
                auto* probe_u64 = reinterpret_cast<__ubuf__ volatile uint64_t*>(pkt_ub);
                const auto tail_gm = pkt_gm + (kDispatchSentinelChunkBytes - kDataBlockBytes);
                wait_until([&]() __aicore__ {
                    backoff();
                    asc_copy_gm2ub_align(
                        pkt_ub, tail_gm, kDispatchNumChunks, kDataBlockBytes, 0, 0, false,
                        asc_load_l2_cache_mode::NOTALLOC_KEEP, kDispatchSentinelChunkBytes, kDataBlockBytes);
                    notify<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                    wait<PIPE_MTE2, PIPE_S>(kDispatchPullProbe);
                    for (uint64_t m = pending_chunks; m != 0ull; m &= m - 1ull) {
                        const uint32_t c = static_cast<uint32_t>(asc_ffz(~m));
                        if (probe_u64[c * kU64PerBlock + (kU64PerBlock - 1u)] != kCombineSentinelU64) {
                            pending_chunks &= ~(uint64_t{1} << c);
                        }
                    }
                    return pending_chunks == 0ull;
                }, [&]() __aicore__ { print_local_timeout(rank_idx); });
                copy_gm_to_ub(pkt_ub, pkt_gm, 1, kDispatchRowBytes, kDispatchRowBytes,
                              asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaWaitSentEnd,
                              src_rank_idx, pull.expert.local_expert_idx, 0u);
            } else {
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUrmaReadEnd,
                              src_rank_idx, pull.expert.local_expert_idx, 0u);
            }
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmBegin,
                          src_rank_idx, pull.pool_block_idx, 1u);
            copy_ub_to_gm(
                kWs.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden),
                pkt_ub, 1, kConfig.hidden, kConfig.hidden, kWriteThroughShare);
            copy_ub_to_gm(
                kWs.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                reinterpret_cast<__ubuf__ int16_t*>(pkt_ub + kConfig.hidden),
                1, kConfig.num_input_sf_pairs, sf_bytes, kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            TL_S4_PROF_SYNC_MTE3(prof_raw);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmEnd,
                          src_rank_idx, pull.pool_block_idx, 1u);
        } else
#endif
        {
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispGm2UbBegin,
                          src_rank_idx, pull.expert.local_expert_idx, rows);
            copy_gm_to_ub(
                kUbPullToken[stage_idx].ptr(),
                kWs.input.acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden),
                rows, kConfig.hidden, src_stride * kConfig.hidden,
                kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_ub(
                kUbPullSF[stage_idx].ptr(),
                kWs.input.acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                rows, kConfig.num_input_sf_pairs, src_stride * sf_bytes,
                kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            TL_S4_PROF_SYNC_MTE2(prof_raw);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispGm2UbEnd,
                          src_rank_idx, pull.expert.local_expert_idx, rows);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmBegin,
                          src_rank_idx, pull.pool_block_idx, rows);

            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            copy_ub_to_gm(
                kWs.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden),
                kUbPullToken[stage_idx].ptr(), rows, kConfig.hidden, dst_stride * kConfig.hidden, kWriteThroughShare);
            copy_ub_to_gm(
                kWs.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                kUbPullSF[stage_idx].ptr(), rows, kConfig.num_input_sf_pairs, dst_stride * sf_bytes, kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            if (rows == 2u) {
                notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx + 1);
            }
            TL_S4_PROF_SYNC_MTE3(prof_raw);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispUb2GmEnd,
                          src_rank_idx, pull.pool_block_idx, rows);
        }

#if TL_S4_OPT_DISP
        deferred[num_deferred++] = {pool_m_idx, token_metadata, src_rank_idx};
        if (rows == 2u) {
            deferred[num_deferred++] = {pool_m_idx + kNumAICores, second_metadata, src_rank_idx};
        }
#else
        const auto store_route = [&](uint64_t dst, uint64_t metadata) __aicore__ {
            const uint32_t tidx = static_cast<uint32_t>(metadata);
            const uint64_t combine_m_idx = kConfig.get_combine_m_idx(tidx % kConfig.num_topk, tidx / kConfig.num_topk);
            if constexpr (!kSGLangSharedExpert) {
                asc_store_dev(kWs.routed.topk_weights.get_ptr<uint32_t>(buffer, dst), static_cast<uint32_t>(metadata >> 32));
            }
            asc_store_dev(kWs.routed.src_metadata.get_ptr(buffer, dst), static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
        };
        store_route(pool_m_idx, token_metadata);
        if (rows == 2u) {
            store_route(pool_m_idx + kNumAICores, second_metadata);
        }
#endif
    }

#if TL_S4_OPT_DISP
    if (num_deferred > 0u) {
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispDeferRouteBegin, num_deferred, 0u, 0u);
    }
    for (uint32_t d = 0; d < num_deferred; ++d) {
        const uint64_t dst = deferred[d].dst;
        const uint64_t metadata = deferred[d].meta;
        const uint32_t srank = deferred[d].src_rank;
        const uint32_t tidx = static_cast<uint32_t>(metadata);
        const uint64_t combine_m_idx = kConfig.get_combine_m_idx(tidx % kConfig.num_topk, tidx / kConfig.num_topk);
        if constexpr (!kSGLangSharedExpert) {
            asc_store_dev(kWs.routed.topk_weights.get_ptr<uint32_t>(buffer, dst), static_cast<uint32_t>(metadata >> 32));
        }
        asc_store_dev(kWs.routed.src_metadata.get_ptr(buffer, dst), static_cast<uint32_t>(combine_m_idx) | (srank << 24));
    }
    if (num_deferred > 0u) {
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispDeferRouteEnd, num_deferred, 0u, 0u);
    }
#endif

    if (pull.m_idx_in_block >= pull.valid_m) {
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispPublishBlockBegin, pull.pool_block_idx, 0u, 0u);
        aiv1_publish_block_progress(buffer, core_idx, kDispatched, st.num_shared_m_blocks + pull.pool_block_idx);
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1DispPublishBlockEnd, pull.pool_block_idx, 0u, 0u);
        if constexpr (kTraceOffset != 0) {
            if (pull.pool_block_idx == 0) {
                trace_stamp(buffer, core_idx, 10);
            }
        }
        ++pull.pool_block_idx;
        pull.m_idx_in_block = core_idx;
#if TL_S4_OPT_DISP
        if constexpr (kLowLatency) {
            if (pull.pool_block_idx < kNumFirstWaveBlocks ||
                (kOptDispPrio &&
                 asc_load_dev(kWs.progress.num_issued_gemms.get_ptr(buffer, core_idx)) == st.epi.num_completed_gemms)) {
                continue;
            }
        }
#endif
    }
#if TL_S4_OPT_DISP
        break;
    }
#endif
}

__aicore__ inline void aiv1_advance_combine_push(
    __gm__ uint8_t* buffer, Aiv1State& st, uint32_t rank_idx, uint32_t core_idx, bool pull_finished = false, int64_t* prof_raw = nullptr) {
    constexpr auto& kConfig = kWs.config;
    auto& push = st.push;
#if TL_S4_COMBINE_URMA
    auto* jetty_state = reinterpret_cast<__ubuf__ Aiv1JettyState*>(static_cast<uintptr_t>(kUbJettyStateAddr));
    auto* wqe_stages = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kUbWqeAddr));
    urma::JettyView<kConfig.num_ranks, kCombineWqeRows + 1u> jetty{jetty_state, wqe_stages, st.urma, rank_idx};
#else
    (void)rank_idx;
#endif
    if (push.pool_block_idx == st.num_routed_m_blocks) {
        return;
    }
    if (push.m_idx_in_block == core_idx &&
        !is_block_ready(buffer, kLinear2Ready, st.num_shared_m_blocks + push.pool_block_idx,
                        kConfig.get_num_linear2_n_blocks())) {
#if TL_S4_COMBINE_URMA
        if (st.urma.num_written_wqes >= st.urma.overlap_rows) {
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitBegin, 0u, st.urma.num_written_wqes, 0u);
            jetty.submit(false);
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitEnd, 0u, 0u, 0u);
        }
#endif
        return;
    }
    const uint32_t pool_block_idx = push.pool_block_idx;
    if (push.m_idx_in_block == core_idx) {
        push.valid_m = push.expert.advance_to(buffer, pool_block_idx);
    }
    const auto src_metadata_base = kWs.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
    const auto src_block = kWs.routed.output.get_ptr(buffer, kConfig.get_ring_m_idx(pool_block_idx) * kConfig.hidden);
    const uint64_t active_bank_elems = st.active_bank * kWs.combine_bank_elems;

    const uint32_t push_rows_per_call =
        (kLowLatency && kCombineUrma && kOptTailComb && pull_finished) ? 8u : (kLowLatency ? 1u : kNumCommRowsPerStep);
    for (uint32_t step_idx = 0; step_idx < push_rows_per_call && push.m_idx_in_block < push.valid_m; ++step_idx) {
        const uint32_t m_idx_in_block = push.m_idx_in_block;
        push.m_idx_in_block += kNumAICores;
        const uint32_t stage_idx = push.stage_idx;
        if (++push.stage_idx == kAiv1NumPushStages) {
            push.stage_idx = 0;
        }
        const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
        const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
        const auto src = src_block + m_idx_in_block * kConfig.hidden;
        const uint32_t dst_rank_idx = combine_metadata >> 24;
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombSend, dst_rank_idx, combine_m_idx, pool_block_idx);

#if TL_S4_COMBINE_URMA
        if (jetty.has_peer(dst_rank_idx)) {
            if (st.urma.num_written_wqes == 0) {
                if (jetty_state->head - jetty_state->start_head + st.urma.batch_rows + 4u >= jetty_state->sq_depth ||
                    jetty_state->completions - jetty_state->completed + 1u >= jetty_state->cq_depth) {
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitBegin, 1u, 0u, 0u);
                    jetty.submit(true);
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitEnd, 1u, 0u, 0u);
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaRetireBegin, 0u, 0u, 0u);
                    jetty.retire();
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaRetireEnd, 0u, 0u, 0u);
                }
                jetty.begin_stage(jetty_state->head);
            }
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaWqeBegin, dst_rank_idx, combine_m_idx, pool_block_idx);
            const uint64_t dst_offset =
                kWs.combine_input.offset +
                (active_bank_elems + static_cast<uint64_t>(combine_m_idx) * kConfig.hidden) * sizeof(bfloat16_t);
            jetty_state->head = jetty.write_at(
                jetty_state->head, dst_rank_idx, dst_offset, src, kConfig.hidden * sizeof(bfloat16_t));
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaWqeEnd, dst_rank_idx, combine_m_idx, pool_block_idx);
            if (st.urma.num_written_wqes == s4_min(st.urma.batch_rows, jetty_state->sq_depth - 4u)) {
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitBegin, 0u, st.urma.num_written_wqes, 1u);
                jetty.submit(false);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitEnd, 0u, 0u, 1u);
            }
            continue;
        }
#endif

        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombMtePushBegin, dst_rank_idx, combine_m_idx, pool_block_idx);
        asc_lock(PIPE_MTE2, stage_idx);
        copy_gm_to_ub(kUbPushToken[stage_idx], src, kConfig.hidden * sizeof(bfloat16_t),
                      asc_load_l2_cache_mode::NOTALLOC_DROP);
        asc_unlock(PIPE_MTE2, stage_idx);

        if constexpr (kSimPushDelayCycles != 0) {
            if (dst_rank_idx != rank_idx) {
                backoff(kSimPushDelayCycles);
            }
        }
        const auto dst = sym_map(
            kWs.combine_input.get_ptr(buffer, active_bank_elems + static_cast<uint64_t>(combine_m_idx) * kConfig.hidden),
            dst_rank_idx, kUbOffsets.ptr());

        asc_lock(PIPE_MTE3, stage_idx);
        copy_ub_to_gm(dst, kUbPushToken[stage_idx].ptr(), 1, kConfig.hidden,
                      kConfig.hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        asc_unlock(PIPE_MTE3, stage_idx);
        TL_S4_PROF_SYNC_MTE3(prof_raw);
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombMtePushEnd, dst_rank_idx, combine_m_idx, pool_block_idx);
        if constexpr (kLowLatency && kCombineUrma && kOptTailComb) {
            break;
        }
    }

    if (push.m_idx_in_block >= push.valid_m) {
        push.m_idx_in_block = core_idx;
        ++push.pool_block_idx;
        if ((!kLowLatency || st.num_routed_m_blocks > kConfig.get_num_ring_blocks()) &&
            (push.pool_block_idx % kNumCompletionMBlocks == 0 ||
             (!kLowLatency && push.pool_block_idx == st.num_routed_m_blocks))) {
#if TL_S4_COMBINE_URMA
            jetty.submit(true);
            jetty.retire();
#endif
            TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombSendBlock, push.pool_block_idx - 1u, 0u, 0u);
            aiv1_publish_block_progress(buffer, core_idx, kCombineSent, st.num_shared_m_blocks + push.pool_block_idx - 1);
        }
#if TL_S4_COMBINE_URMA
        if constexpr (kLowLatency && kOptTailComb) {
            const bool is_last_block = (push.pool_block_idx == st.num_routed_m_blocks);
            if (is_last_block) {
                if (st.urma.num_written_wqes > 0u || st.urma.has_unsignaled != 0u) {
                    const bool can_signal =
                        (jetty_state->completions - jetty_state->completed + 1u < jetty_state->cq_depth) &&
                        (jetty_state->head - jetty_state->start_head + 2u < jetty_state->sq_depth);
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitBegin, can_signal ? 2u : 0u, st.urma.num_written_wqes, 2u);
                    jetty.submit(can_signal);
                    TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitEnd, can_signal ? 2u : 0u, 0u, 2u);
                }
            } else if (st.urma.num_written_wqes >= st.urma.overlap_rows &&
                       !is_block_ready(buffer, kLinear2Ready, st.num_shared_m_blocks + push.pool_block_idx,
                                       kConfig.get_num_linear2_n_blocks())) {
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitBegin, 0u, st.urma.num_written_wqes, 3u);
                jetty.submit(false);
                TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombUrmaSubmitEnd, 0u, 0u, 3u);
            }
        }
#endif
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
    float rms_eps,
    int64_t* prof_raw = nullptr) {
    constexpr auto& kConfig = kWs.config;
    constexpr uint32_t kNumFirstWaveBlocks = cdiv(kNumAICores, kConfig.get_num_linear1_n_blocks());
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    const bool pull_finished =
        (!kOptStreamE0 || st.e0_pull_synced != 0u) &&
        (st.metadata_ready != 0) &&
        (st.pull.pool_block_idx == st.num_routed_m_blocks);
#if TL_S4_DISPATCH_URMA
    if (pull_finished && st.disp_reset_pending) {
        auto* jetty_state = reinterpret_cast<__ubuf__ Aiv1JettyState*>(static_cast<uintptr_t>(kUbJettyStateAddr));
        auto* wqe_stages = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kUbWqeAddr));
        urma::JettyView<kConfig.num_ranks, kCombineWqeRows + 1u> jetty{jetty_state, wqe_stages, st.urma, rank_idx};
        aiv1_reset_dispatch_bank(buffer, st, jetty, core_idx, prof_raw);
    }
#endif
    if (pull_finished &&
        (st.epi.phase == BlockPhase::kDone || (kLowLatency && st.epi.phase == BlockPhase::kSharedLinear2)) &&
        (kLowLatency || st.published_prefix == ~uint64_t{0}) && st.push.pool_block_idx == st.num_routed_m_blocks) {
        TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
        return 1;
    }
    bool stream_e0_prog = false;
    if constexpr (kOptStreamE0) {
        if (st.e0_pull_synced == 0u) {
            stream_e0_prog = aiv1_advance_stream_e0(buffer, st, rank_idx, core_idx, prof_raw);
        }
    }
    if (!pull_finished && (!kOptStreamE0 || st.e0_pull_synced != 0u) &&
        (st.metadata_ready != 0 || (kLowLatency && st.pull.pool_block_idx < kNumFirstWaveBlocks))) {
        aiv1_advance_dispatch_pull(buffer, st, rank_idx, core_idx, prof_raw);
    }
    if (st.metadata_ready != 0) {
        aiv1_advance_combine_push(buffer, st, rank_idx, core_idx, pull_finished, prof_raw);
    }
    if constexpr (!kLowLatency) {
        if (pull_finished && st.epi.m_idx_in_block == 0) {
            advance_combine_reduce<false>(
                buffer, output, num_tokens, st.active_bank, st.reduce, kAiv1UbReduceInputs, rms_eps, rms_weight, 2,
                static_cast<uint32_t*>(nullptr), nullptr, nullptr, nullptr, nullptr, prof_raw);
        }
    } else {
        const bool progressed =
            stream_e0_prog ||
            (st.pull.pool_block_idx != st.prev_prog[0]) || (st.pull.m_idx_in_block != st.prev_prog[1]) ||
            (st.epi.num_completed_gemms != st.prev_prog[2]) || (st.epi.m_idx_in_block != st.prev_prog[3]) ||
            (st.push.pool_block_idx != st.prev_prog[4]) || (st.push.m_idx_in_block != st.prev_prog[5]);
        if (!progressed) {
            if constexpr (kSentinel) {
                if (st.epi.phase == BlockPhase::kSharedLinear2 &&
                    asc_load_dev(kWs.progress.num_issued_gemms.get_ptr(buffer, core_idx)) > st.epi.num_completed_gemms) {
                    int32_t dummy_meta[8];
                    aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true, prof_raw);
                    return 0;
                }
            }
#if TL_S4_PROF_ENABLE
            if (prof_raw != nullptr) {
                uint32_t wr = 0u;
                if (st.metadata_ready == 0) {
                    wr |= tl_mega_s4_prof::kWaitMeta;
                }
                if (!pull_finished && (st.metadata_ready != 0 || st.pull.pool_block_idx < kNumFirstWaveBlocks)) {
                    wr |= tl_mega_s4_prof::kWaitDisp;
                }
                if (st.epi.phase == BlockPhase::kSharedLinear1 || st.epi.phase == BlockPhase::kLinear1) {
                    wr |= tl_mega_s4_prof::kWaitEpiL1;
                } else if (st.epi.phase == BlockPhase::kLinear2) {
                    wr |= tl_mega_s4_prof::kWaitEpiL2;
                }
                if (st.metadata_ready != 0 && st.push.pool_block_idx < st.num_routed_m_blocks) {
                    wr |= tl_mega_s4_prof::kWaitCombL2;
                }
                if (wr == 0u) {
                    wr = tl_mega_s4_prof::kWaitEpiL1;
                }
                tl_mega_s4_prof::wait_state_set(
                    buffer, prof_raw, tl_mega_s4_prof::kEvAiv1IdleWaitBegin, wr,
                    (st.pull.pool_block_idx << 8) | (st.push.pool_block_idx & 0xFFu),
                    st.epi.num_completed_gemms);
            }
#endif
#if TL_S4_OPT_DISP
            backoff(st.pull.pool_block_idx < kNumFirstWaveBlocks ? 16u : 64u);
#else
            backoff();
#endif
        } else {
            TL_S4_PROF_WAIT_CLR(buffer, prof_raw);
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
    float rms_eps
#if TL_S4_COMBINE_URMA
    , __gm__ int32_t* urma_rows
#endif
    , int64_t* prof_raw = nullptr
) {
    constexpr auto& kConfig = kWs.config;
    auto& st = *reinterpret_cast<Aiv1State*>(st_raw);
    trace_stamp(buffer, core_idx, 11);
    const auto num_issued_gemms_ptr = kWs.progress.num_issued_gemms.get_ptr(buffer, core_idx);
#if TL_S4_COMBINE_URMA
    {
        auto* jetty_state = reinterpret_cast<__ubuf__ Aiv1JettyState*>(static_cast<uintptr_t>(kUbJettyStateAddr));
        auto* wqe_stages = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kUbWqeAddr));
        urma::JettyView<kConfig.num_ranks, kCombineWqeRows + 1u> jetty{jetty_state, wqe_stages, st.urma, rank_idx};
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombFinalSubmitBegin, core_idx, 0u, 0u);
        jetty.submit(true);
        wait<PIPE_MTE3, PIPE_S>(kCombineWqeDone);
        TL_S4_PROF_EV(buffer, prof_raw, tl_mega_s4_prof::kEvAiv1CombFinalSubmitEnd, core_idx, 0u, 0u);
        const uint32_t num_urma_rows = jetty_state->committed_head - st.urma.initial_head - st.urma.num_nop_wqes;
        asc_store_dev(urma_rows + core_idx, static_cast<int32_t>(num_urma_rows));
        while (st.epi.phase != BlockPhase::kDone && asc_load_dev(num_issued_gemms_ptr) > st.epi.num_completed_gemms) {
            int32_t dummy_meta[8];
            aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true);
        }
        if (st.epi.phase == BlockPhase::kNone) {
            int32_t dummy_meta[8];
            aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true);
        }
#if TL_S4_DISPATCH_URMA
        if (st.disp_reset_pending) {
            aiv1_reset_dispatch_bank(buffer, st, jetty, core_idx, prof_raw);
        }
#endif
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        auto urma_drain = urma::DrainState::capture(jetty_state);
        combine_reduce_final(buffer, output, num_tokens, rank_idx, kCanAiv0StaticPreReduce ? (kNumAICores + core_idx) : (2 * core_idx + 1), st.active_bank, st.prev_tokens,
                             st.reduce, rms_weight, rms_eps,
                             [&]() __aicore__ {
                                 while (st.epi.phase != BlockPhase::kDone &&
                                        (st.epi.phase == BlockPhase::kNone ||
                                         asc_load_dev(num_issued_gemms_ptr) > st.epi.num_completed_gemms)) {
                                     int32_t dummy_meta[8];
                                     aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true, prof_raw);
                                 }
                                 return st.epi.phase == BlockPhase::kDone && urma_drain.poll_ready();
                             }, prof_raw);
    }
#else
    if constexpr (kSentinel) {
        while (st.epi.phase != BlockPhase::kDone && asc_load_dev(num_issued_gemms_ptr) > st.epi.num_completed_gemms) {
            int32_t dummy_meta[8];
            aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true);
        }
        if (st.epi.phase == BlockPhase::kNone) {
            int32_t dummy_meta[8];
            aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true);
        }
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
    } else if constexpr (kLowLatency) {
        if constexpr (!kHasRMSNorm) {
            notify<PIPE_MTE3, PIPE_MTE2, final_reduce_stages()>(kReduceEmpty);
        } else {
            notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, 0);
        }
        asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
        asc_sync_inter_wait(PIPE_MTE3, kCombinePushRetiredID);
        if constexpr (kSimTailDelayCycles != 0) {
            backoff(kSimTailDelayCycles);
        }
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += kNumAICores) {
            copy_ub_to_gm(
                sym_map(kWs.combine_ready_prefix.get_ptr<uint32_t>(buffer, rank_idx),
                        (rank_idx + step_idx) % kConfig.num_ranks, kUbOffsets.ptr()),
                kUbReadySentinel.ptr<uint32_t>(), 1, 8, kDataBlockBytes, asc_store_l2_cache_mode::NOTALLOC_CLEAN);
        }
    }
    trace_stamp(buffer, core_idx, 12);
    combine_reduce_final(buffer, output, num_tokens, rank_idx, kCanAiv0StaticPreReduce ? (kNumAICores + core_idx) : (2 * core_idx + 1), st.active_bank, st.prev_tokens,
                         st.reduce, rms_weight, rms_eps,
                         [&]() __aicore__ {
                             if constexpr (kSentinel) {
                                 while (st.epi.phase != BlockPhase::kDone &&
                                        (st.epi.phase == BlockPhase::kNone ||
                                         asc_load_dev(num_issued_gemms_ptr) > st.epi.num_completed_gemms)) {
                                     int32_t dummy_meta[8];
                                     aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true);
                                 }
                             } else if (st.epi.phase != BlockPhase::kDone) {
                                 int32_t dummy_meta[8];
                                 aiv1_poll_epilogue_impl(buffer, st, num_tokens, rank_idx, core_idx, dummy_meta, true, prof_raw);
                             }
                             return st.epi.phase == BlockPhase::kDone;
                         }, prof_raw);
#endif
    asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    if constexpr (kSentinel) {
        asc_sync_data_barrier(DSB_DDR);
    }
    trace_stamp(buffer, core_idx, 13);
}

}  // namespace tl_mega_s4
