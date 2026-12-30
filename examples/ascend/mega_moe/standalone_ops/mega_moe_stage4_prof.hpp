// Instruction-unit-level get_sys_cnt() timeline profiler (v4) for Stage 4 Mega-MoE.
//
// Key properties:
//   1. Compile-time opt-in via TL_S4_PROF_ENABLE (default 0 -> expands to no-ops, 0B / 0 insts).
//   2. Compact 16B 2-store packed event format (same binary layout as v3, 4096 events/core = 6.29 MB/rank).
//   3. Edge-triggered wait-state coalescing (local[4]=active_wait_key, local[5]=iters):
//      a spinning AIV1 polling loop emits ONLY 2 events (Begin/End) per continuous wait state
//      instead of per iteration, eliminating overflow and keeping distortion minimal (<3%).
//   4. Two sync modes (TL_S4_PROF_SYNC_MODE):
//        0 (overlap, default): zero extra pipe-to-PIPE_S syncs (preserves true overlap).
//        1 (pipe_sync): inserts collision-free pipe-to-PIPE_S syncs before unit *_END tags
//           (MTE2/MTE1/M/FIX/MTE3 -> S via EVENT_ID6, PIPE_V -> S via EVENT_ID7).
//   5. Auto-closes any open coalesced wait span right before emitting a non-wrapper leaf event
//      so wait intervals and active work intervals never overlap in Perfetto.

#ifndef TL_MEGA_S4_PROF_HPP
#define TL_MEGA_S4_PROF_HPP

#include <cstdint>

#ifndef TL_S4_PROF_ENABLE
#define TL_S4_PROF_ENABLE 0
#endif

#if TL_S4_PROF_ENABLE

#include <c_api/asc_simd.h>

#ifndef TL_S4_PROF_OFFSET
#define TL_S4_PROF_OFFSET 0ull
#endif
#ifndef TL_S4_PROF_NUM_BLOCKS
#define TL_S4_PROF_NUM_BLOCKS 32
#endif
#ifndef TL_S4_PROF_MAX_EVENTS
#define TL_S4_PROF_MAX_EVENTS 4096
#endif
#ifndef TL_S4_PROF_CLOCK_MHZ
#define TL_S4_PROF_CLOCK_MHZ 1000
#endif
#ifndef TL_S4_PROF_SYNC_MODE
#define TL_S4_PROF_SYNC_MODE 0
#endif

namespace tl_mega_s4_prof {

inline constexpr uint32_t kMagic = 0x544C5052u;  // "PRLT"
inline constexpr uint32_t kVersion = 4u;         // v4: v3 layout + V4/DispURMA + coalesced AIV1 wait tags
inline constexpr uint32_t kNumRoles = 3u;
inline constexpr uint32_t kHeaderBytes = 128u;
inline constexpr uint32_t kDescBytes = 32u;
inline constexpr uint32_t kEventBytes = 16u;
inline constexpr uint32_t kMaxCores = TL_S4_PROF_NUM_BLOCKS;
inline constexpr uint32_t kMaxEvents = TL_S4_PROF_MAX_EVENTS;
inline constexpr bool kSyncPipes = (TL_S4_PROF_SYNC_MODE != 0);

inline constexpr uint32_t kRoleAic = 0u;
inline constexpr uint32_t kRoleAiv0 = 1u;
inline constexpr uint32_t kRoleAiv1 = 2u;

inline constexpr uint64_t kDescBase = kHeaderBytes;
inline constexpr uint64_t kEventsBase =
    static_cast<uint64_t>(kHeaderBytes) + static_cast<uint64_t>(kNumRoles) * kMaxCores * kDescBytes;
inline constexpr uint64_t kTotalBytes =
    kEventsBase + static_cast<uint64_t>(kNumRoles) * kMaxCores * kMaxEvents * kEventBytes;

// Global header fields (u32 indices)
inline constexpr uint32_t kHdrMagic = 0u;
inline constexpr uint32_t kHdrVersion = 1u;
inline constexpr uint32_t kHdrNumRoles = 2u;
inline constexpr uint32_t kHdrNumBlocks = 3u;
inline constexpr uint32_t kHdrMaxEvents = 4u;
inline constexpr uint32_t kHdrEventBytes = 5u;
inline constexpr uint32_t kHdrClockMhz = 6u;
inline constexpr uint32_t kHdrFlags = 7u;
inline constexpr uint32_t kHdrNumRanks = 8u;
inline constexpr uint32_t kHdrNumExperts = 9u;
inline constexpr uint32_t kHdrNumSharedExperts = 10u;
inline constexpr uint32_t kHdrNumMaxTokens = 11u;
inline constexpr uint32_t kHdrNumTopk = 12u;
inline constexpr uint32_t kHdrHidden = 13u;
inline constexpr uint32_t kHdrIntermediate = 14u;
inline constexpr uint32_t kHdrProfOffsetLo = 15u;
inline constexpr uint32_t kHdrProfOffsetHi = 16u;
inline constexpr uint32_t kHdrProfBytesLo = 17u;
inline constexpr uint32_t kHdrProfBytesHi = 18u;
inline constexpr uint32_t kHdrSyncMode = 19u;
inline constexpr uint32_t kHdrDispUrmaExperts = 20u;

// Descriptor u32 indices
inline constexpr uint32_t kDescCount = 2u;     // u32 @ byte 8
inline constexpr uint32_t kDescOverflow = 3u;  // u32 @ byte 12
inline constexpr uint32_t kDescRole = 4u;      // u32 @ byte 16
inline constexpr uint32_t kDescCore = 5u;      // u32 @ byte 20

enum Tag : uint32_t {
    kEvInitDone = 1u,

    // AIC (10..41)
    kEvAicWaitMetaBegin = 10u,
    kEvAicWaitMetaEnd = 11u,
    kEvAicTaskBegin = 12u,
    kEvAicTaskEnd = 13u,
    kEvAicWaitInputBegin = 14u,
    kEvAicWaitInputEnd = 15u,
    kEvAicWaitOutputBegin = 16u,
    kEvAicWaitOutputEnd = 17u,
    kEvAicL1Handoff = 18u,

    kEvAicCopyShBBegin = 20u,
    kEvAicCopyShBEnd = 21u,
    kEvAicCopySFBegin = 22u,
    kEvAicCopySFEnd = 23u,
    kEvAicCopyABegin = 24u,
    kEvAicCopyAEnd = 25u,
    kEvAicWaitL1BBegin = 26u,
    kEvAicWaitL1BEnd = 27u,
    kEvAicLoadL0ABegin = 28u,
    kEvAicLoadL0AEnd = 29u,
    kEvAicMadN0Begin = 30u,
    kEvAicMadN0End = 31u,
    kEvAicMadN1Begin = 32u,
    kEvAicMadN1End = 33u,
    kEvAicStoreL0CBegin = 34u,
    kEvAicStoreL0CEnd = 35u,

    kEvAicCleanupWaitReadyBegin = 36u,
    kEvAicCleanupWaitReadyEnd = 37u,
    kEvAicCleanupInterSyncBegin = 38u,
    kEvAicCleanupInterSyncEnd = 39u,
    kEvAicCleanupZeroBegin = 40u,
    kEvAicCleanupZeroEnd = 41u,

    // AIV0 (50..63)
    kEvAiv0MetaBegin = 50u,
    kEvAiv0MetaDone = 51u,
    kEvAiv0TaskBegin = 52u,
    kEvAiv0TaskEnd = 53u,
    kEvAiv0Fp4Gm2UbBegin = 54u,
    kEvAiv0Fp4Gm2UbEnd = 55u,
    kEvAiv0Fp4DequantBegin = 56u,
    kEvAiv0Fp4DequantEnd = 57u,
    kEvAiv0WaitL1BEmptyBegin = 58u,
    kEvAiv0WaitL1BEmptyEnd = 59u,
    kEvAiv0NzUb2L1Begin = 60u,
    kEvAiv0NzUb2L1End = 61u,
    kEvAiv0FinalReduceBegin = 62u,
    kEvAiv0FinalReduceEnd = 63u,

    // AIV1 (70..103)
    kEvAiv1InitDone = 70u,
    kEvAiv1EpiSwiGLUBegin = 72u,
    kEvAiv1EpiSwiGLUEnd = 73u,
    kEvAiv1EpiFinishBegin = 74u,
    kEvAiv1EpiFinishEnd = 75u,
    kEvAiv1EpiL2Publish = 76u,

    kEvAiv1DispWaitMetaBegin = 80u,
    kEvAiv1DispWaitMetaEnd = 81u,
    kEvAiv1DispMetaObserved = 82u,
    kEvAiv1DispGm2UbBegin = 83u,
    kEvAiv1DispGm2UbEnd = 84u,
    kEvAiv1DispUb2GmBegin = 85u,
    kEvAiv1DispUb2GmEnd = 86u,
    kEvAiv1DispPublishBlockBegin = 87u,
    kEvAiv1DispPublishBlockEnd = 88u,

    kEvAiv1CombSend = 90u,
    kEvAiv1CombUrmaWqeBegin = 91u,
    kEvAiv1CombUrmaWqeEnd = 92u,
    kEvAiv1CombUrmaSubmitBegin = 93u,
    kEvAiv1CombUrmaSubmitEnd = 94u,
    kEvAiv1CombUrmaRetireBegin = 95u,
    kEvAiv1CombUrmaRetireEnd = 96u,
    kEvAiv1CombMtePushBegin = 97u,
    kEvAiv1CombMtePushEnd = 98u,
    kEvAiv1CombSendBlock = 99u,
    kEvAiv1CombFinalSubmitBegin = 100u,
    kEvAiv1CombFinalSubmitEnd = 101u,
    kEvAiv1FinalReduceBegin = 102u,
    kEvAiv1FinalReduceEnd = 103u,

    // Shared Final Reduce units (AIV0 + AIV1, 110..121)
    kEvRedSentinelResetBegin = 110u,
    kEvRedSentinelResetEnd = 111u,
    kEvRedWaitSharedBegin = 112u,
    kEvRedWaitSharedEnd = 113u,
    kEvRedTokenGm2UbBegin = 114u,
    kEvRedTokenGm2UbEnd = 115u,
    kEvRedTokenVecRmsBegin = 116u,
    kEvRedTokenVecRmsEnd = 117u,
    kEvRedTokenUb2GmBegin = 118u,
    kEvRedTokenUb2GmEnd = 119u,
    kEvCombineRecvTokenStart = 120u,
    kEvCombineRecvTokenDone = 121u,

    // v4 additions: AIV1 coalesced waits + V4 opt + Selective Dispatch URMA (122..143)
    kEvAiv1IdleWaitBegin = 122u,         // a0=reason_mask, a1=(pull_blk<<8)|push_blk, a2=epi_done
    kEvAiv1IdleWaitEnd = 123u,           // a0=reason_mask, a1=iters
    kEvAiv1DispUrmaLaunchBegin = 124u,   // a0=kDispatchUrmaExperts
    kEvAiv1DispUrmaLaunchEnd = 125u,     // a0=kDispatchUrmaExperts, a1=wqes_sent
    kEvAiv1DispUrmaWaitSentBegin = 126u, // a0=src_rank, a1=local_expert
    kEvAiv1DispUrmaWaitSentEnd = 127u,
    kEvAiv1DispUrmaReadBegin = 128u,     // a0=src_rank, a1=local_expert
    kEvAiv1DispUrmaReadEnd = 129u,
    kEvAiv1DispResetBankBegin = 130u,    // a0=reset_bank
    kEvAiv1DispResetBankEnd = 131u,
    kEvAiv1DispDeferRouteBegin = 132u,   // a0=num_deferred
    kEvAiv1DispDeferRouteEnd = 133u,
    kEvAiv1EpiWaitL2Begin = 134u,        // a0=is_shared, a1=pool_blk
    kEvAiv1EpiWaitL2End = 135u,
    kEvRedPrereduceBegin = 136u,         // a0=tok, a1=slot
    kEvRedPrereduceEnd = 137u,
    kEvRedWaitRoutedBegin = 138u,        // a0=1 (coalesced)
    kEvRedWaitRoutedEnd = 139u,          // a0=1, a1=iters
    kEvRedWaitDrainBegin = 140u,         // a0=1 (coalesced: epilogue_done / urma_drain)
    kEvRedWaitDrainEnd = 141u,           // a0=1, a1=iters
    kEvRedPreloadRoutedBegin = 142u,     // a0=tok
    kEvRedPreloadRoutedEnd = 143u,
    // AIV0 Coop First-Wave Dispatch (B3 / B3b, 144..159)
    kEvAiv0CoopDispWaitPrefixBegin = 144u, // a0=pool_blk
    kEvAiv0CoopDispWaitPrefixEnd = 145u,   // a0=pool_blk, a1=valid_m
    kEvAiv0CoopDispWaitMetaBegin = 146u,   // a0=cur_rank, a1=local_expert
    kEvAiv0CoopDispWaitMetaEnd = 147u,     // a0=cur_rank, a1=local_expert
    kEvAiv0CoopDispUrmaReadBegin = 148u,   // a0=cur_rank, a1=local_expert
    kEvAiv0CoopDispUrmaReadEnd = 149u,     // a0=cur_rank, a1=local_expert, a2=pending
    kEvAiv0CoopDispUrmaWaitSentBegin = 150u, // a0=cur_rank, a1=local_expert
    kEvAiv0CoopDispUrmaWaitSentEnd = 151u,
    kEvAiv0CoopDispGm2UbBegin = 152u,      // a0=cur_rank, a1=local_expert
    kEvAiv0CoopDispGm2UbEnd = 153u,
    kEvAiv0CoopDispUb2GmBegin = 154u,      // a0=cur_rank, a1=pool_blk, a2=is_urma
    kEvAiv0CoopDispUb2GmEnd = 155u,
    kEvAiv0CoopDispPublishBlkBegin = 156u, // a0=pool_blk
    kEvAiv0CoopDispPublishBlkEnd = 157u,
    kEvAiv0CoopDispWaitAllMetaBegin = 158u,
    kEvAiv0CoopDispWaitAllMetaEnd = 159u,
};

// AIV1 idle wait reason bitmask (a0 for kEvAiv1IdleWaitBegin/End)
inline constexpr uint32_t kWaitMeta = 1u << 0;
inline constexpr uint32_t kWaitDisp = 1u << 1;
inline constexpr uint32_t kWaitEpiL1 = 1u << 2;
inline constexpr uint32_t kWaitEpiL2 = 1u << 3;
inline constexpr uint32_t kWaitCombL2 = 1u << 4;

__attribute__((noinline)) __aicore__ int64_t get_sys_cnt_safe() {
    return get_sys_cnt();
}

__aicore__ inline void sync_mte2_to_s() {
    if constexpr (kSyncPipes) {
        asc_sync_notify(PIPE_MTE2, PIPE_S, static_cast<event_t>(6));
        asc_sync_wait(PIPE_MTE2, PIPE_S, static_cast<event_t>(6));
    }
}

__aicore__ inline void sync_mte1_to_s() {
    if constexpr (kSyncPipes) {
        asc_sync_notify(PIPE_MTE1, PIPE_S, static_cast<event_t>(6));
        asc_sync_wait(PIPE_MTE1, PIPE_S, static_cast<event_t>(6));
    }
}

__aicore__ inline void sync_m_to_s() {
    if constexpr (kSyncPipes) {
        asc_sync_notify(PIPE_M, PIPE_S, static_cast<event_t>(6));
        asc_sync_wait(PIPE_M, PIPE_S, static_cast<event_t>(6));
    }
}

__aicore__ inline void sync_fix_to_s() {
    if constexpr (kSyncPipes) {
        asc_sync_notify(PIPE_FIX, PIPE_S, static_cast<event_t>(6));
        asc_sync_wait(PIPE_FIX, PIPE_S, static_cast<event_t>(6));
    }
}

__aicore__ inline void sync_v_to_s() {
    if constexpr (kSyncPipes) {
        asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(7));
        asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(7));
    }
}

__aicore__ inline void sync_mte3_to_s() {
    if constexpr (kSyncPipes) {
        asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(6));
        asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(6));
    }
}

__aicore__ inline __gm__ uint8_t* prof_base(__gm__ uint8_t* ws) {
    return ws + static_cast<uint64_t>(TL_S4_PROF_OFFSET);
}

__aicore__ inline __gm__ uint32_t* desc_u32(__gm__ uint8_t* ws, uint32_t role, uint32_t core) {
    const uint64_t off = kDescBase + (static_cast<uint64_t>(role) * kMaxCores + core) * kDescBytes;
    return reinterpret_cast<__gm__ uint32_t*>(prof_base(ws) + off);
}

__aicore__ inline uint32_t profile_flags() {
    uint32_t flags = 0u;
#if TL_S4_LOW_LATENCY
    flags |= 1u << 0;
#endif
#if TL_S4_USE_SENTINEL
    flags |= 1u << 1;
#endif
#if TL_S4_COMBINE_URMA
    flags |= 1u << 2;
#endif
#if TL_S4_HAS_RMS_NORM
    flags |= 1u << 3;
#endif
#if TL_S4_SGLANG_SHARED
    flags |= 1u << 4;
#endif
#if TL_S4_SOFT_CLAMP
    flags |= 1u << 5;
#endif
#if TL_S4_PROF_SYNC_MODE
    flags |= 1u << 6;
#endif
#if TL_S4_DISPATCH_URMA
    flags |= 1u << 7;
#endif
#if TL_S4_OPT_META
    flags |= 1u << 8;
#endif
#if TL_S4_OPT_DISP
    flags |= 1u << 9;
#endif
#if TL_S4_OPT_AIV0_PREREDUCE
    flags |= 1u << 10;
#endif
#if TL_S4_OPT_SCALAR_DISP_PUB
    flags |= 1u << 11;
#endif
#if TL_S4_OPT_COOP_DISP_AIV0
    flags |= 1u << 12;
#endif
    return flags;
}

__aicore__ inline void emit_raw(
    __gm__ uint8_t* ws, uint64_t* local, uint64_t ts, uint32_t tag, uint32_t a0, uint32_t a1, uint32_t a2) {
    const uint64_t idx = local[1];
    if (idx >= static_cast<uint64_t>(kMaxEvents)) {
        local[3] += 1;
        return;
    }
    const uint32_t role_core = static_cast<uint32_t>(local[2]);
    const uint64_t off = kEventsBase + (static_cast<uint64_t>(role_core) * kMaxEvents + idx) * kEventBytes;
    auto* rec64 = reinterpret_cast<__gm__ uint64_t*>(prof_base(ws) + off);
    const uint64_t packed =
        (static_cast<uint64_t>(tag & 0xFFu)) |
        (static_cast<uint64_t>(a0 & 0xFFFFu) << 8) |
        (static_cast<uint64_t>(a1 & 0xFFFFFFu) << 24) |
        (static_cast<uint64_t>(a2 & 0xFFFFu) << 48);
    asc_store_dev(rec64 + 0, ts);
    asc_store_dev(rec64 + 1, packed);
    local[1] = idx + 1;
}

__aicore__ inline bool is_wrapper_tag(uint32_t tag) {
    return tag == kEvAicTaskBegin || tag == kEvAicTaskEnd ||
           tag == kEvAiv0TaskBegin || tag == kEvAiv0TaskEnd ||
           tag == kEvAiv0FinalReduceBegin || tag == kEvAiv0FinalReduceEnd ||
           tag == kEvAiv1FinalReduceBegin || tag == kEvAiv1FinalReduceEnd;
}

// local_raw points at a 6 x int64 local allocation:
//   local[0]=t0, local[1]=cursor, local[2]=role*kMaxCores+core, local[3]=overflow,
//   local[4]=active_wait_key (0 or (begin_tag<<16)|reason), local[5]=wait_iters
__aicore__ inline void init(__gm__ uint8_t* ws, int64_t* local_raw, uint32_t role, uint32_t core) {
    auto* local = reinterpret_cast<uint64_t*>(local_raw);
    const uint64_t t0 = static_cast<uint64_t>(get_sys_cnt_safe());
    local[0] = t0;
    local[1] = 0;
    local[2] = static_cast<uint64_t>(role) * kMaxCores + core;
    local[3] = 0;
    local[4] = 0;
    local[5] = 0;

    auto* desc = desc_u32(ws, role, core);
    auto* desc64 = reinterpret_cast<__gm__ uint64_t*>(desc);
    asc_store_dev(desc64 + 0, t0);
    asc_store_dev(desc + kDescCount, uint32_t{0});
    asc_store_dev(desc + kDescOverflow, uint32_t{0});
    asc_store_dev(desc + kDescRole, role);
    asc_store_dev(desc + kDescCore, core);
    asc_store_dev(desc64 + 3, uint64_t{0});

    if (role == kRoleAic && core == 0u) {
        auto* hdr = reinterpret_cast<__gm__ uint32_t*>(prof_base(ws));
        asc_store_dev(hdr + kHdrMagic, kMagic);
        asc_store_dev(hdr + kHdrVersion, kVersion);
        asc_store_dev(hdr + kHdrNumRoles, kNumRoles);
        asc_store_dev(hdr + kHdrNumBlocks, kMaxCores);
        asc_store_dev(hdr + kHdrMaxEvents, kMaxEvents);
        asc_store_dev(hdr + kHdrEventBytes, kEventBytes);
        asc_store_dev(hdr + kHdrClockMhz, static_cast<uint32_t>(TL_S4_PROF_CLOCK_MHZ));
        asc_store_dev(hdr + kHdrFlags, profile_flags());
        asc_store_dev(hdr + kHdrNumRanks, static_cast<uint32_t>(TL_S4_NUM_RANKS));
        asc_store_dev(hdr + kHdrNumExperts, static_cast<uint32_t>(TL_S4_NUM_EXPERTS));
        asc_store_dev(hdr + kHdrNumSharedExperts, static_cast<uint32_t>(TL_S4_NUM_SHARED_EXPERTS));
        asc_store_dev(hdr + kHdrNumMaxTokens, static_cast<uint32_t>(TL_S4_NUM_MAX_TOKENS));
        asc_store_dev(hdr + kHdrNumTopk, static_cast<uint32_t>(TL_S4_NUM_TOPK));
        asc_store_dev(hdr + kHdrHidden, static_cast<uint32_t>(TL_S4_HIDDEN));
        asc_store_dev(hdr + kHdrIntermediate, static_cast<uint32_t>(TL_S4_INTERMEDIATE));
        asc_store_dev(hdr + kHdrProfOffsetLo, static_cast<uint32_t>(static_cast<uint64_t>(TL_S4_PROF_OFFSET) & 0xffffffffull));
        asc_store_dev(hdr + kHdrProfOffsetHi, static_cast<uint32_t>(static_cast<uint64_t>(TL_S4_PROF_OFFSET) >> 32));
        asc_store_dev(hdr + kHdrProfBytesLo, static_cast<uint32_t>(static_cast<uint64_t>(kTotalBytes) & 0xffffffffull));
        asc_store_dev(hdr + kHdrProfBytesHi, static_cast<uint32_t>(static_cast<uint64_t>(kTotalBytes) >> 32));
        asc_store_dev(hdr + kHdrSyncMode, static_cast<uint32_t>(TL_S4_PROF_SYNC_MODE));
#ifdef TL_S4_DISPATCH_URMA_EXPERTS
        asc_store_dev(hdr + kHdrDispUrmaExperts, static_cast<uint32_t>(TL_S4_DISPATCH_URMA_EXPERTS));
#else
        asc_store_dev(hdr + kHdrDispUrmaExperts, uint32_t{0});
#endif
    }
}

__aicore__ inline void wait_state_clear(__gm__ uint8_t* ws, int64_t* local_raw) {
    auto* local = reinterpret_cast<uint64_t*>(local_raw);
    const uint64_t prev = local[4];
    if (prev != 0ull) {
        const uint64_t ts = static_cast<uint64_t>(get_sys_cnt_safe());
        emit_raw(ws, local, ts, static_cast<uint32_t>(prev >> 16) + 1u,
                 static_cast<uint32_t>(prev & 0xFFFFu), static_cast<uint32_t>(local[5]), 0u);
        local[4] = 0ull;
        local[5] = 0ull;
    }
}

__aicore__ inline void wait_state_set(
    __gm__ uint8_t* ws, int64_t* local_raw, uint32_t begin_tag, uint32_t reason, uint32_t a1 = 0u, uint32_t a2 = 0u) {
    auto* local = reinterpret_cast<uint64_t*>(local_raw);
    const uint64_t key = (reason != 0u) ? ((static_cast<uint64_t>(begin_tag) << 16) | (reason & 0xFFFFu)) : 0ull;
    const uint64_t prev = local[4];
    if (key == prev) {
        if (key != 0ull) {
            local[5] += 1ull;
        }
        return;
    }
    const uint64_t ts = static_cast<uint64_t>(get_sys_cnt_safe());
    if (prev != 0ull) {
        emit_raw(ws, local, ts, static_cast<uint32_t>(prev >> 16) + 1u,
                 static_cast<uint32_t>(prev & 0xFFFFu), static_cast<uint32_t>(local[5]), 0u);
    }
    local[4] = key;
    local[5] = 0ull;
    if (key != 0ull) {
        emit_raw(ws, local, ts, begin_tag, reason, a1, a2);
    }
}

__aicore__ inline void event(
    __gm__ uint8_t* ws, int64_t* local_raw, uint32_t tag, uint32_t a0 = 0u, uint32_t a1 = 0u, uint32_t a2 = 0u) {
    auto* local = reinterpret_cast<uint64_t*>(local_raw);
    const uint64_t ts = static_cast<uint64_t>(get_sys_cnt_safe());
    const uint64_t prev = local[4];
    if (prev != 0ull && !is_wrapper_tag(tag)) {
        const uint32_t prev_end = static_cast<uint32_t>(prev >> 16) + 1u;
        if (tag != prev_end) {
            emit_raw(ws, local, ts, prev_end,
                     static_cast<uint32_t>(prev & 0xFFFFu), static_cast<uint32_t>(local[5]), 0u);
            local[4] = 0ull;
            local[5] = 0ull;
        }
    }
    emit_raw(ws, local, ts, tag, a0, a1, a2);
}

__aicore__ inline void finalize(__gm__ uint8_t* ws, int64_t* local_raw) {
    wait_state_clear(ws, local_raw);
    auto* local = reinterpret_cast<uint64_t*>(local_raw);
    const uint32_t role_core = static_cast<uint32_t>(local[2]);
    const uint32_t role = role_core / kMaxCores;
    const uint32_t core = role_core % kMaxCores;
    auto* desc = desc_u32(ws, role, core);
    auto* desc64 = reinterpret_cast<__gm__ uint64_t*>(desc);
    const uint64_t t_end = static_cast<uint64_t>(get_sys_cnt_safe());
    asc_store_dev(desc + kDescCount, static_cast<uint32_t>(local[1]));
    asc_store_dev(desc + kDescOverflow, static_cast<uint32_t>(local[3]));
    asc_store_dev(desc64 + 3, t_end);
    asc_sync_data_barrier(DSB_DDR);
}

}  // namespace tl_mega_s4_prof

#define TL_S4_PROF_EV(ws, pr, tag, a0, a1, a2)                                      \
    do {                                                                            \
        if ((pr) != nullptr) {                                                      \
            tl_mega_s4_prof::event((ws), (pr), (tag), (a0), (a1), (a2));            \
        }                                                                           \
    } while (false)

#define TL_S4_PROF_WAIT_SET(ws, pr, btag, reason, a1, a2)                           \
    do {                                                                            \
        if ((pr) != nullptr) {                                                      \
            tl_mega_s4_prof::wait_state_set((ws), (pr), (btag), (reason), (a1), (a2)); \
        }                                                                           \
    } while (false)

#define TL_S4_PROF_WAIT_CLR(ws, pr)                                                 \
    do {                                                                            \
        if ((pr) != nullptr) {                                                      \
            tl_mega_s4_prof::wait_state_clear((ws), (pr));                          \
        }                                                                           \
    } while (false)

#define TL_S4_PROF_SYNC_MTE2(pr) do { if ((pr) != nullptr) tl_mega_s4_prof::sync_mte2_to_s(); } while (false)
#define TL_S4_PROF_SYNC_V(pr)    do { if ((pr) != nullptr) tl_mega_s4_prof::sync_v_to_s(); } while (false)
#define TL_S4_PROF_SYNC_MTE3(pr) do { if ((pr) != nullptr) tl_mega_s4_prof::sync_mte3_to_s(); } while (false)

#else  // TL_S4_PROF_ENABLE == 0

#define TL_S4_PROF_EV(ws, pr, tag, a0, a1, a2) do {} while (false)
#define TL_S4_PROF_WAIT_SET(ws, pr, btag, reason, a1, a2) do {} while (false)
#define TL_S4_PROF_WAIT_CLR(ws, pr) do {} while (false)
#define TL_S4_PROF_SYNC_MTE2(pr) do {} while (false)
#define TL_S4_PROF_SYNC_V(pr) do {} while (false)
#define TL_S4_PROF_SYNC_MTE3(pr) do {} while (false)

#endif  // TL_S4_PROF_ENABLE

#endif  // TL_MEGA_S4_PROF_HPP
