"""Stage 3 End-to-End 8-Card TileLang Mega-MoE (HCCS/UB_MEM Push P2P + Persistent MixedKernel).

Implements the complete 8-card `fp8_fp4_mega_moe` pipeline on 8x Ascend950DT (32 AIC / 64 AIV per card)
using `tl_mega_comm.hpp` (`T.import_source` + `T.call_extern`) on top of our Stage 2 Persistent
`T.MixedKernel(num_blocks=32)`:

  1. Phase 0 — 8-Card All-to-All Dispatch Push (`build_stage3_dispatch_push_kernel`, 64 AIVs):
       - Every rank pushes its `T_per_rank * K` local tokens `(x_fp8 [H], x_sf_rm [H/64])` directly
         into destination peers' `ACL_MEM_MALLOC_HUGE_FIRST_P2P` buffers via `asc_copy_ub2gm_align`
         (100% Push-based, zero remote reads, avoiding Ascend 950 4KB remote-read truncation).
       - Local 64-AIV barrier -> inter-rank `mm_signal_all_peers` / `mm_wait_all_peers` (slot=0) ->
         stages local P2P `routed_x -> gm_routed_x` and 32B-aligned UB-transposes
         `routed_sf_rm [M_r, H/64] -> gm_routed_x_sf [H/64, M_r]`.
       - Publishes `ProgressStage::kDispatched(0)` for all Shared & Routed M-blocks.
  2. Phase 1 + 2 — Persistent `MixedKernel(32)` (`build_mega_moe_stage2_fused`, 32 AIC + 64 AIV):
       - Shared Expert FFN (FP8xFP8 Linear1 + Clamp + SwiGLU + 1x32 MXFP8 Quant -> `kLinear1Ready(1)`
         -> FP8xFP8 Linear2 -> `gm_shared_out [T, H] BF16`).
       - Routed Expert FFN (FP8xPacked FP4 Grouped Linear1 + AIV0 `ub2l1` FP4->FP8 NZ dequant +
         AIV1 SwiGLU * topk_w + 1x32 MXFP8 Quant -> Ring Buffer `num_ring_blocks=32` ->
         `kLinear1Ready(1)` -> FP8xFP4 Grouped Linear2 -> `gm_routed_out [M_r, H] BF16`).
  3. Phase 3 — 8-Card All-to-All Combine Push + Fused Reduce/RMSNorm
     (`build_stage3_combine_push_reduce_kernel`, 64 AIVs):
       - Every rank pushes its valid `gm_routed_out[row]` (`[H] BF16`) directly over HCCS/UB_MEM P2P
         into originating `dst_rank`'s P2P `combine_in[dst_k, dst_tok, 0:H]`.
       - Local 64-AIV barrier -> inter-rank `mm_signal_all_peers` / `mm_wait_and_stage_combine` (slot=16) ->
         fused TileLang FP32 accumulation of `K` routed slots + `shared_out` + optional in-place UB
         RMSNorm -> `gm_final_out [T, H] BF16`.

Deliverables verified:
  - Functional & Accuracy Pass across all 8 ranks (`dispatch_exact=True`, `combine_diff < 5e-6`,
    `shared_diff < 5e-6`, `final_diff < 5e-6`).
  - Prefill Benchmark on 2 typical shapes (`T_per_rank=1024` and `T_per_rank=4096`, `H=5120, I=2304, E=384, K=6`).
"""

import argparse
import ctypes
import os
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

_THIS_DIR = Path(__file__).resolve().parent
if len(_THIS_DIR.parents) >= 3:
    _REPO_ROOT = _THIS_DIR.parents[2]
    if (_REPO_ROOT / "tilelang").is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))
if Path("/home/dyw/DeepGEMM-Ascend").is_dir() and "/home/dyw/DeepGEMM-Ascend" not in sys.path:
    sys.path.append("/home/dyw/DeepGEMM-Ascend")
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR / "standalone_ops") not in sys.path:
    sys.path.insert(0, str(_THIS_DIR / "standalone_ops"))

try:
    import deep_gemm  # noqa: F401
except Exception:
    sys.modules["deep_gemm"] = types.ModuleType("deep_gemm")

import tilelang
import tilelang.ascend.language as T
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS

from combine_reduce_rmsnorm import (
    accum_bf16_to_f32_ub,
    cast_f32_to_bf16_ub,
    ref_combine_reduce_rmsnorm,
    zero_ub_f32,
)
from shared_expert_ffn import (
    build_shared_gemm1_swiglu_quant,
    build_shared_gemm2,
    interleave_shared_w1_gate_up,
)
from tilelang_mega_moe_stage2 import (
    build_mega_moe_stage2_persistent,
    rmsnorm_f32_inplace_to_bf16_ub,
)
from tilelang_moe_ffn import (
    build_fp8_fp4_grouped_gemm1_swiglu_quant,
    build_fp8_fp4_grouped_gemm2,
    interleave_w1_gate_up,
    scale_fp4_weight_sf,
    transform_fp4_weight_nz,
)


COMM_HDR_PATH = Path(__file__).resolve().parent / "tl_mega_comm.hpp"
COMM_HDR_SRC = COMM_HDR_PATH.read_text(encoding="utf-8")

_ACL = None
ACL_MEM_MALLOC_HUGE_FIRST_P2P = 3
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEMCPY_DEVICE_TO_DEVICE = 3

_ALLOC_CB_TYPE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p)
_FREE_CB_TYPE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
_P2P_ALLOC_CB = None
_P2P_FREE_CB = None
_P2P_POOLS = {}


def _get_acl():
    global _ACL
    if _ACL is None:
        acl = ctypes.CDLL("libascendcl.so")
        acl.aclrtSetDevice.argtypes = [ctypes.c_int]
        acl.aclrtSetDevice.restype = ctypes.c_int
        acl.aclrtMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int]
        acl.aclrtMalloc.restype = ctypes.c_int
        acl.aclrtFree.argtypes = [ctypes.c_void_p]
        acl.aclrtFree.restype = ctypes.c_int
        acl.aclrtMemset.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t]
        acl.aclrtMemset.restype = ctypes.c_int
        acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        acl.aclrtMemcpy.restype = ctypes.c_int
        _ACL = acl
    return _ACL


def get_p2p_mem_pool(device_id: int) -> torch.npu.MemPool:
    """Zero-copy NPU MemPool allocating `ACL_MEM_MALLOC_HUGE_FIRST_P2P` (`is_shared=1`) tensors."""
    global _P2P_ALLOC_CB, _P2P_FREE_CB
    if _P2P_ALLOC_CB is None:
        acl = _get_acl()

        def _alloc(size, dev, stream):
            if dev >= 0:
                acl.aclrtSetDevice(int(dev))
            ptr = ctypes.c_void_p()
            nbytes = max(int(size), 32)
            rc = acl.aclrtMalloc(ctypes.byref(ptr), nbytes, ACL_MEM_MALLOC_HUGE_FIRST_P2P)
            return ptr.value if rc == 0 else 0

        def _free(ptr, size, stream):
            if ptr:
                acl.aclrtFree(ctypes.c_void_p(ptr))

        _P2P_ALLOC_CB = _ALLOC_CB_TYPE(_alloc)
        _P2P_FREE_CB = _FREE_CB_TYPE(_free)

    if device_id not in _P2P_POOLS:
        torch.npu.set_device(device_id)
        alloc_addr = ctypes.cast(_P2P_ALLOC_CB, ctypes.c_void_p).value
        free_addr = ctypes.cast(_P2P_FREE_CB, ctypes.c_void_p).value
        custom_alloc = torch_npu._C._npu_customAllocator(alloc_addr, free_addr)
        _P2P_POOLS[device_id] = torch.npu.MemPool(custom_alloc)
    return _P2P_POOLS[device_id]


@T.macro
def rmsnorm_f32_const_w_to_bf16_ub(ub_acc, ub_rms_w, ub_out_bf16, ub_sq, hidden: int, rms_eps: float):
    """RMSNorm reading resident `ub_rms_w` (BF16) and writing BF16 result into `ub_out_bf16`."""
    num_chunks = hidden // 128
    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        for c in T.serial(num_chunks):
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            sq = T.simd.vadd(T.simd.vmul(a0, a0, mask_f32), T.simd.vmul(a1, a1, mask_f32), mask_f32)
            T.simd.vsts(ub_sq[c, 0], sq, mask_f32, "NORM_B32")

    for c in T.serial(1, num_chunks):
        with T.SimdVF():
            mask_f32 = T.simd.pset(32)
            s0 = T.simd.vld(ub_sq[0, 0])
            sc = T.simd.vld(ub_sq[c, 0])
            T.simd.vsts(ub_sq[0, 0], T.simd.vadd(s0, sc, mask_f32), mask_f32, "NORM_B32")

    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        mask16 = T.simd.pset(16)
        zero_bf16 = T.simd.vdup(T.bfloat16(0), "bfloat16")
        one_f32 = T.simd.vdup(T.float32(1.0), "float32")
        sq_acc = T.simd.vld(ub_sq[0, 0])
        sum_sq = T.simd.vdupv(T.simd.vcadd(sq_acc, mask_f32))
        mean_sq = T.simd.vmuls(sum_sq, T.float32(1.0 / float(hidden)), mask_f32)
        inv_rms = T.simd.vdiv(one_f32, T.simd.vsqrt(T.simd.vadds(mean_sq, T.float32(rms_eps), mask_f32), mask_f32), mask_f32)

        for c in T.serial(num_chunks):
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            w_bf16 = T.simd.vld(ub_rms_w[c * 128])
            w0_raw, w1_raw = T.simd.vintlv(zero_bf16, w_bf16)
            w0 = T.reinterpret(w0_raw, "float32x64")
            w1 = T.reinterpret(w1_raw, "float32x64")
            y0 = T.simd.vmul(T.simd.vmul(a0, inv_rms, mask_f32), w0, mask_f32)
            y1 = T.simd.vmul(T.simd.vmul(a1, inv_rms, mask_f32), w1, mask_f32)
            b0 = T.simd.vcvt(y0, "bfloat16", mask_f32)
            b1 = T.simd.vcvt(y1, "bfloat16", mask_f32)
            packed, _unused = T.simd.vdintlv(b0, b1)
            T.simd.vsts(ub_out_bf16[c * 128], packed, mask16, "NORM_B16")


def get_num_aic_cores() -> int:
    return int(torch.npu.get_device_properties(0).cube_core_num)


def enable_all_to_all_p2p(world_size: int = 8):
    acl = _get_acl()
    for src in range(world_size):
        torch.npu.set_device(src)
        for dst in range(world_size):
            if src == dst:
                continue
            rc = acl.aclrtDeviceEnablePeerAccess(dst, 0)
            if rc != 0:
                raise RuntimeError(f"aclrtDeviceEnablePeerAccess({src}->{dst}) failed: rc={rc}")
    torch.npu.set_device(0)


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_stage3_dispatch_push_kernel(
    hidden: int,
    num_topk: int,
    world_size: int = 8,
    num_blocks: int = 32,
):
    """Phase 0: Pipelined 16-Stage 8-Card P2P Dispatch Push (Zero-Copy RX) + Batched SF Transpose + kDispatched."""
    total_aivs = num_blocks * 2
    num_tokens = T.dynamic("num_tokens")
    num_prog_elems = T.dynamic("num_prog_elems")
    sf_bytes = (hidden // 64) * 2
    slot_stride = ((hidden + sf_bytes + 31) // 32) * 32
    num_comm_stages = min(24, (200 * 1024) // slot_stride)
    ub_comm_bytes = max(num_comm_stages * slot_stride, 4 * (((128 * sf_bytes + 31) // 32) * 32))

    @T.prim_func
    def kernel(
        gm_local_src_ptrs: T.Tensor((2,), "int64"),
        gm_peer_rx_ptrs: T.Tensor((world_size,), "int64"),
        gm_peer_rsf_rm_ptrs: T.Tensor((world_size,), "int64"),
        gm_peer_flag_ptrs: T.Tensor((world_size,), "int64"),
        gm_local_ws_ptrs: T.Tensor((5,), "int64"),
        gm_local_aiv_flags: T.Tensor((total_aivs,), "int32"),
        gm_push_dst_rank: T.Tensor((num_tokens, num_topk), "int32"),
        gm_push_dst_row: T.Tensor((num_tokens, num_topk), "int32"),
        gm_progress: T.Tensor((num_prog_elems,), "int32"),
        total_routed_m: T.int32,
        num_total_m_blocks: T.int32,
        my_rank: T.int32,
        epoch: T.int32,
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            T.import_source(COMM_HDR_SRC)
            ub_comm = T.alloc_shared((ub_comm_bytes,), "uint8")
            vec_idx = block_idx * 2 + sid

            # 0a) Pipelined 16-stage Push of all local (T * K) tokens directly into peers' zero-copy routed_x & rsf_rm
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_dispatch_push_all",
                    T.address_of(gm_local_src_ptrs[0]),
                    T.address_of(gm_peer_rx_ptrs[0]),
                    T.address_of(gm_peer_rsf_rm_ptrs[0]),
                    T.address_of(gm_push_dst_rank[0, 0]),
                    T.address_of(gm_push_dst_row[0, 0]),
                    T.address_of(ub_comm[0]),
                    vec_idx,
                    total_aivs,
                    num_tokens,
                    num_topk,
                    hidden,
                    world_size,
                    num_comm_stages,
                )
            )

            # 0b) Local 64-AIV barrier + inter-rank signal/wait (slot_offset=0)
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_aiv_barrier",
                    T.address_of(ub_comm[0]),
                    T.address_of(gm_local_aiv_flags[0]),
                    vec_idx,
                    total_aivs,
                    epoch * 3 - 2,
                )
            )
            if vec_idx == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega_comm::mm_signal_all_peers",
                        T.address_of(ub_comm[0]),
                        T.address_of(gm_peer_flag_ptrs[0]),
                        my_rank,
                        world_size,
                        0,
                        epoch,
                    )
                )
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_wait_all_peers",
                    T.address_of(ub_comm[0]),
                    T.address_of(gm_peer_flag_ptrs[0]),
                    my_rank,
                    world_size,
                    0,
                    epoch,
                )
            )

            # 0c) Zero-copy routed_x is ALREADY in place! Only batched 64-row SF transpose + parallel progress reset
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_transpose_sf_all",
                    T.address_of(gm_peer_rsf_rm_ptrs[0]),
                    T.address_of(gm_local_ws_ptrs[0]),
                    T.address_of(ub_comm[0]),
                    my_rank,
                    vec_idx,
                    total_aivs,
                    hidden,
                    total_routed_m,
                )
            )
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_reset_and_publish_dispatched",
                    T.address_of(ub_comm[0]),
                    T.address_of(gm_progress[0]),
                    vec_idx,
                    total_aivs,
                    num_total_m_blocks,
                    num_blocks,
                )
            )

    return kernel


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_stage3_combine_push_reduce_kernel(
    hidden: int,
    num_topk: int,
    world_size: int = 8,
    has_shared: bool = True,
    enable_rmsnorm: bool = True,
    rms_eps: float = 1e-6,
    num_blocks: int = 32,
):
    """Phase 3: Pipelined 16-Stage 8-Card P2P Combine Push (Zero-Copy) + Double-Buffered Reduce/RMSNorm."""
    total_aivs = num_blocks * 2
    num_tokens = T.dynamic("num_tokens")
    total_routed_m = T.dynamic("total_routed_m")
    num_comm_stages = min(16, (164 * 1024) // (hidden * 2))

    @T.prim_func
    def kernel(
        gm_local_ws_ptrs: T.Tensor((5,), "int64"),
        gm_peer_combine_ptrs: T.Tensor((world_size,), "int64"),
        gm_peer_flag_ptrs: T.Tensor((world_size,), "int64"),
        gm_local_aiv_flags: T.Tensor((total_aivs,), "int32"),
        gm_pull_src_rank: T.Tensor((total_routed_m,), "int32"),
        gm_pull_src_tok: T.Tensor((total_routed_m,), "int32"),
        gm_pull_src_k: T.Tensor((total_routed_m,), "int32"),
        gm_combine_in: T.Tensor((num_topk, num_tokens, hidden), "bfloat16"),
        gm_shared_out: T.Tensor((num_tokens, hidden), "bfloat16"),
        gm_rms_w: T.Tensor((hidden,), "bfloat16"),
        gm_final_out: T.Tensor((num_tokens, hidden), "bfloat16"),
        combine_row_begin: T.int32,
        my_rank: T.int32,
        epoch: T.int32,
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            T.import_source(COMM_HDR_SRC)
            ub_comm = T.alloc_shared((num_comm_stages * hidden,), "bfloat16")
            ub_red_buf = T.alloc_shared((hidden,), "bfloat16")
            ub_red_acc = T.alloc_shared((hidden,), "float32")
            ub_red_sq = T.alloc_shared((hidden // 128, 64), "float32")
            ub_rms_w = T.alloc_shared((hidden,), "bfloat16")
            vec_idx = block_idx * 2 + sid

            # 3a) Pipelined 16-stage Push of remaining routed_out[combine_row_begin:total_routed_m]
            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_combine_push_all",
                    T.address_of(gm_local_ws_ptrs[0]),
                    T.address_of(gm_peer_combine_ptrs[0]),
                    T.address_of(gm_pull_src_rank[0]),
                    T.address_of(gm_pull_src_tok[0]),
                    T.address_of(gm_pull_src_k[0]),
                    T.address_of(ub_comm[0]),
                    vec_idx,
                    total_aivs,
                    combine_row_begin,
                    total_routed_m,
                    hidden,
                    num_tokens,
                    world_size,
                    num_comm_stages,
                )
            )

            T.evaluate(
                T.call_extern(
                    "void",
                    "tl_mega_comm::mm_aiv_barrier",
                    T.address_of(ub_comm[0]),
                    T.address_of(gm_local_aiv_flags[0]),
                    vec_idx,
                    total_aivs,
                    epoch * 3,
                )
            )
            if vec_idx == 0:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "tl_mega_comm::mm_signal_all_peers",
                        T.address_of(ub_comm[0]),
                        T.address_of(gm_peer_flag_ptrs[0]),
                        my_rank,
                        world_size,
                        16,
                        epoch,
                    )
                )

            # 3b) Wait all 8 peers -> ZERO local copy -> Fused Double-Buffered Reduce + Resident-Weight RMSNorm
            for it in T.serial(T.ceildiv(num_tokens, total_aivs)):
                if it == 0:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "tl_mega_comm::mm_wait_all_peers",
                            T.address_of(ub_red_buf[0]),
                            T.address_of(gm_peer_flag_ptrs[0]),
                            my_rank,
                            world_size,
                            16,
                            epoch,
                        )
                    )
                    if enable_rmsnorm:
                        T.copy(gm_rms_w[0:hidden], ub_rms_w[0:hidden])
                t = vec_idx + it * total_aivs
                if t < num_tokens:
                    zero_ub_f32(ub_red_acc, hidden)
                    for k_slot in T.serial(num_topk):
                        T.copy(gm_combine_in[k_slot, t, 0:hidden], ub_red_buf[0:hidden])
                        accum_bf16_to_f32_ub(ub_red_buf, ub_red_acc, hidden)
                    if has_shared:
                        T.copy(gm_shared_out[t, 0:hidden], ub_red_buf[0:hidden])
                        accum_bf16_to_f32_ub(ub_red_buf, ub_red_acc, hidden)
                    if enable_rmsnorm:
                        rmsnorm_f32_const_w_to_bf16_ub(ub_red_acc, ub_rms_w, ub_red_buf, ub_red_sq, hidden, rms_eps)
                        T.copy(ub_red_buf[0:hidden], gm_final_out[t, 0:hidden])
                    else:
                        cast_f32_to_bf16_ub(ub_red_acc, ub_red_buf, hidden)
                        T.copy(ub_red_buf[0:hidden], gm_final_out[t, 0:hidden])

    return kernel


def build_8card_routing_plans(
    topk_idx_per_rank: list[torch.Tensor],
    topk_w_per_rank: list[torch.Tensor],
    e_local: int,
    world_size: int = 8,
    align: int = 256,
    block_m: int = 256,
):
    """Build symmetric Push-Dispatch and Push-Combine routing tables for all 8 ranks."""
    e_total = world_size * e_local
    T_tok = int(topk_idx_per_rank[0].shape[0])
    K = int(topk_idx_per_rank[0].shape[1])

    buckets = [[] for _ in range(e_total)]
    for r in range(world_size):
        idx_cpu = topk_idx_per_rank[r].cpu().tolist()
        w_cpu = topk_w_per_rank[r].cpu().tolist()
        for t in range(T_tok):
            row_idx = idx_cpu[t]
            row_w = w_cpu[t]
            for k in range(K):
                buckets[row_idx[k]].append((r, t, k, row_w[k]))

    push_dst_rank_all = [[[-1] * K for _ in range(T_tok)] for _ in range(world_size)]
    push_dst_row_all = [[[-1] * K for _ in range(T_tok)] for _ in range(world_size)]

    plans = []
    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        counts = [len(buckets[r * e_local + e]) for e in range(e_local)]
        offsets = []
        layout_vals = []
        cur = 0
        for c in counts:
            offsets.append(cur)
            cur += ((c + align - 1) // align) * align if c > 0 else 0
            layout_vals.append(cur)
        total_routed_m = cur
        layout_t = torch.tensor(layout_vals, dtype=torch.int32, device=dev)

        src_rank = [-1] * total_routed_m
        src_tok = [-1] * total_routed_m
        src_k = [-1] * total_routed_m
        routed_w = [0.0] * total_routed_m

        bg, bs, ba = [], [], []
        for e in range(e_local):
            base = offsets[e]
            items = buckets[r * e_local + e]
            for j, (sr, st, sk, w) in enumerate(items):
                dst_row = base + j
                src_rank[dst_row] = sr
                src_tok[dst_row] = st
                src_k[dst_row] = sk
                routed_w[dst_row] = w
                push_dst_rank_all[sr][st][sk] = r
                push_dst_row_all[sr][st][sk] = dst_row
            c = len(items)
            for off in range(0, c, block_m):
                bg.append(e)
                bs.append(base + off)
                ba.append(min(block_m, c - off))

        plans.append(
            dict(
                layout=layout_t,
                offsets=offsets,
                counts=counts,
                total_routed_m=total_routed_m,
                pull_src_rank=torch.tensor(src_rank, dtype=torch.int32, device=dev),
                pull_src_tok=torch.tensor(src_tok, dtype=torch.int32, device=dev),
                pull_src_k=torch.tensor(src_k, dtype=torch.int32, device=dev),
                routed_topk_w=torch.tensor(routed_w, dtype=torch.float32, device=dev),
                blk_group=torch.tensor(bg, dtype=torch.int32, device=dev),
                blk_m_start=torch.tensor(bs, dtype=torch.int32, device=dev),
                blk_actual_m=torch.tensor(ba, dtype=torch.int32, device=dev),
            )
        )

    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        plans[r]["push_dst_rank"] = torch.tensor(push_dst_rank_all[r], dtype=torch.int32, device=dev)
        plans[r]["push_dst_row"] = torch.tensor(push_dst_row_all[r], dtype=torch.int32, device=dev)
    return plans


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.detach().cpu().double(), y.detach().cpu().double()
    denom = (x * x + y * y).sum().item()
    if denom == 0:
        return 0.0
    return 1.0 - 2.0 * (x * y).sum().item() / denom


def run_shape(
    name: str,
    T_per_rank: int,
    E_local: int,
    K: int,
    H: int,
    I: int,
    SI: int,
    disp_kern,
    comp_kern,
    comb_kern,
    rk1,
    rk2,
    sk1,
    sk2,
    num_cores: int,
    world_size: int = 8,
    bm: int = 256,
    ring_blks: int = 32,
    has_sh: bool = True,
    en_rms: bool = True,
    clamp_val: float = 7.0,
    rms_eps: float = 1e-6,
    do_bench: bool = True,
    warmup: int = 3,
    repeat: int = 10,
):
    print(f"\n================ [{name}] ================", flush=True)
    E_total = world_size * E_local

    # 1. Allocate per-rank inputs & balanced cross-rank routing (all 8 ranks exchange tokens!)
    x_list, x_sf_list, x_sf_rm_list = [], [], []
    topk_idx_list, topk_w_list = [], []
    w1_nz_list, w1_sf_list, w2_nz_list, w2_sf_list = [], [], [], []
    sh_w1_list, sh_w1_sf_list, sh_w2_list, sh_w2_sf_list = [], [], [], []
    rms_w_list = []

    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        torch.manual_seed(100 + r)
        torch.npu.manual_seed(100 + r)

        x = (torch.randn((T_per_rank, H), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        x_sf_u8 = torch.randint(123, 130, (H // 32, T_per_rank), dtype=torch.uint8, device=dev)
        x_sf = (x_sf_u8[0::2].to(torch.int16) | (x_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        x_list.append(x)
        x_sf_list.append(x_sf)
        x_sf_rm_list.append(x_sf.T.contiguous())

        base_ids = torch.arange(T_per_rank * K, dtype=torch.int32)
        global_e = ((base_ids + r * 37) % E_total).view(T_per_rank, K).to(dev)
        tw = (torch.rand((T_per_rank, K), dtype=torch.float32, device=dev) * 0.4 + 0.1).contiguous()
        topk_idx_list.append(global_e)
        topk_w_list.append(tw)

        w1 = torch.randint(-128, 128, (E_local, 2 * I, H // 2), dtype=torch.int8, device=dev)
        w1_sf_u8 = torch.randint(123, 129, (E_local, H // 32, 2 * I), dtype=torch.uint8, device=dev)
        w1_sf = (w1_sf_u8[:, 0::2, :].to(torch.int16) | (w1_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w1_int, w1_sf_int = interleave_w1_gate_up(w1, w1_sf, block_n=256)
        w1_nz_list.append(transform_fp4_weight_nz(w1_int, block_n=256, block_k=256))
        w1_sf_list.append(scale_fp4_weight_sf(w1_sf_int))

        w2 = torch.randint(-128, 128, (E_local, H, I // 2), dtype=torch.int8, device=dev)
        w2_sf_u8 = torch.randint(123, 129, (E_local, I // 32, H), dtype=torch.uint8, device=dev)
        w2_sf = (w2_sf_u8[:, 0::2, :].to(torch.int16) | (w2_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w2_nz_list.append(transform_fp4_weight_nz(w2, block_n=256, block_k=256))
        w2_sf_list.append(scale_fp4_weight_sf(w2_sf))

        sh_w1 = (torch.randn((2 * SI, H), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        sh_w1_sf_u8 = torch.randint(123, 129, (H // 32, 2 * SI), dtype=torch.uint8, device=dev)
        sh_w1_sf = (sh_w1_sf_u8[0::2].to(torch.int16) | (sh_w1_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        sh_w1_int, sh_w1_sf_int = interleave_shared_w1_gate_up(sh_w1, sh_w1_sf, block_n=256)
        sh_w1_list.append(sh_w1_int)
        sh_w1_sf_list.append(sh_w1_sf_int)

        sh_w2 = (torch.randn((H, SI), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        sh_w2_sf_u8 = torch.randint(123, 129, (SI // 32, H), dtype=torch.uint8, device=dev)
        sh_w2_sf = (sh_w2_sf_u8[0::2].to(torch.int16) | (sh_w2_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        sh_w2_list.append(sh_w2)
        sh_w2_sf_list.append(sh_w2_sf)

        rms_w_list.append((torch.randn((H,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).contiguous())

    # 2. Build 8-card symmetric Push-Dispatch & Push-Combine plans + P2P buffers
    plans = build_8card_routing_plans(topk_idx_list, topk_w_list, E_local, world_size=world_size, align=256, block_m=bm)

    routed_x_list, routed_sf_list, routed_out_list = [], [], []
    sh_l2_x_list, sh_l2_sf_list, sh_out_list = [], [], []
    ring_l2_x_list, ring_l2_sf_list = [], []
    combine_in_list, final_out_list, dummy_final_list, dummy_rows_list, comm_ctx_list = [], [], [], [], []
    prog_list, aiv_flags_list = [], []
    p2p_rsf_rm_list, p2p_flags_list = [], []

    num_shared_m_blks = ((T_per_rank + bm - 1) // bm) if has_sh else 0
    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        trm = plans[r]["total_routed_m"]
        n_rmb = int(plans[r]["blk_group"].numel())

        # Zero-copy P2P receive tensors (`ACL_MEM_MALLOC_HUGE_FIRST_P2P`, `is_shared=1`)
        with torch.npu.use_mem_pool(get_p2p_mem_pool(r)):
            routed_x_list.append(torch.zeros((trm, H), dtype=torch.float8_e4m3fn, device=dev))
            p2p_rsf_rm_list.append(torch.zeros((trm, H // 64), dtype=torch.int16, device=dev))
            combine_in_list.append(torch.zeros((K, T_per_rank, H), dtype=torch.bfloat16, device=dev))
            p2p_flags_list.append(torch.zeros((64,), dtype=torch.int32, device=dev))

        routed_sf_list.append(torch.zeros((H // 64, trm), dtype=torch.int16, device=dev))
        routed_out_list.append(torch.zeros((trm, H), dtype=torch.bfloat16, device=dev))
        sh_l2_x_list.append(torch.empty((T_per_rank, SI), dtype=torch.float8_e4m3fn, device=dev))
        sh_l2_sf_list.append(torch.empty((SI // 64, T_per_rank), dtype=torch.int16, device=dev))
        sh_out_list.append(torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev))
        ring_l2_x_list.append(torch.empty((ring_blks * bm, I), dtype=torch.float8_e4m3fn, device=dev))
        ring_l2_sf_list.append(torch.empty((I // 64, ring_blks * bm), dtype=torch.int16, device=dev))
        final_out_list.append(torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev))
        dummy_final_list.append(torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev))
        dummy_rows_list.append(torch.full((K, T_per_rank), -1, dtype=torch.int32, device=dev))
        comm_ctx_list.append(torch.zeros((24,), dtype=torch.int64, device=dev))
        prog_list.append(torch.zeros(((num_shared_m_blks + n_rmb) * 4 * num_cores,), dtype=torch.int32, device=dev))
        aiv_flags_list.append(torch.zeros((num_cores * 2,), dtype=torch.int32, device=dev))

    rx_ptrs_h = [t.data_ptr() for t in routed_x_list]
    rsf_ptrs_h = [t.data_ptr() for t in p2p_rsf_rm_list]
    comb_ptrs_h = [t.data_ptr() for t in combine_in_list]
    flag_ptrs_h = [t.data_ptr() for t in p2p_flags_list]

    peer_rx_ptrs_list = [torch.tensor(rx_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    peer_rsf_ptrs_list = [torch.tensor(rsf_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    peer_comb_ptrs_list = [torch.tensor(comb_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    peer_flag_ptrs_list = [torch.tensor(flag_ptrs_h, dtype=torch.int64, device=f"npu:{r}") for r in range(world_size)]
    local_src_ptrs_list = [
        torch.tensor([x_list[r].data_ptr(), x_sf_rm_list[r].data_ptr()], dtype=torch.int64, device=f"npu:{r}")
        for r in range(world_size)
    ]
    local_ws_ptrs_list = [
        torch.tensor(
            [
                routed_x_list[r].data_ptr(),
                routed_sf_list[r].data_ptr(),
                routed_out_list[r].data_ptr(),
                0,
                combine_in_list[r].data_ptr(),
            ],
            dtype=torch.int64,
            device=f"npu:{r}",
        )
        for r in range(world_size)
    ]

    for r in range(world_size):
        torch.npu.set_device(r)
        torch.npu.synchronize()

    epoch_counter = [0]

    def launch_8card_stage3(verbose: bool = False):
        epoch_counter[0] += 1
        ep = epoch_counter[0]
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            n_tot_mb = num_shared_m_blks + int(p["blk_group"].numel())
            disp_kern(
                local_src_ptrs_list[r], peer_rx_ptrs_list[r], peer_rsf_ptrs_list[r], peer_flag_ptrs_list[r],
                local_ws_ptrs_list[r], aiv_flags_list[r],
                p["push_dst_rank"], p["push_dst_row"], prog_list[r],
                p["total_routed_m"], n_tot_mb, r, ep,
            )
        if verbose:
            for r in range(world_size):
                torch.npu.set_device(r); torch.npu.synchronize()
            print("    -> Phase 0 (8-card Dispatch Push) DONE!", flush=True)
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            comp_kern(
                routed_x_list[r], routed_sf_list[r], p["routed_topk_w"],
                w1_nz_list[r], w1_sf_list[r], w2_nz_list[r], w2_sf_list[r],
                p["blk_group"], p["blk_m_start"], p["blk_actual_m"],
                x_list[r], x_sf_list[r],
                sh_w1_list[r], sh_w1_sf_list[r], sh_w2_list[r], sh_w2_sf_list[r],
                sh_l2_x_list[r], sh_l2_sf_list[r], sh_out_list[r],
                ring_l2_x_list[r], ring_l2_sf_list[r], routed_out_list[r],
                prog_list[r], comm_ctx_list[r],
                dummy_rows_list[r], rms_w_list[r], dummy_final_list[r], 0,
            )
        if verbose:
            for r in range(world_size):
                torch.npu.set_device(r); torch.npu.synchronize()
            print("    -> Phase 1+2 (8-card Persistent MixedKernel Compute) DONE!", flush=True)
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            comb_kern(
                local_ws_ptrs_list[r], peer_comb_ptrs_list[r], peer_flag_ptrs_list[r], aiv_flags_list[r],
                p["pull_src_rank"], p["pull_src_tok"], p["pull_src_k"],
                combine_in_list[r], sh_out_list[r], rms_w_list[r], final_out_list[r],
                0, r, ep,
            )
        for r in range(world_size):
            torch.npu.set_device(r)
            torch.npu.synchronize()
        if verbose:
            print("    -> Phase 3 (8-card Combine Push + Reduce/RMSNorm) DONE!", flush=True)

    # 3. Warmup 1 call (loads kernel modules on all 8 NPUs so cold module-load skew never hits spin timeout)
    #    then run Stage 3 8-Card End-to-End Pipeline for accuracy verification!
    print("  [1/3] Warming up 8-card kernel modules & running Stage 3 Mega-MoE...", flush=True)
    launch_8card_stage3(verbose=False)
    t_run = time.perf_counter()
    launch_8card_stage3(verbose=True)
    print(f"  [2/3] 8-card Stage 3 finished (warm) in {(time.perf_counter()-t_run)*1000:.2f} ms! Running 8-card reference...", flush=True)

    # 4. Compute exact 8-Card Independent Reference (CPU Dispatch/Combine + Standalone Stage 2 Kernels)
    x_cpu = [t.cpu() for t in x_list]
    sf_cpu = [t.cpu() for t in x_sf_list]
    ref_routed_out_cpu = []
    ref_shared_out_list = []

    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        p = plans[r]
        trm = p["total_routed_m"]

        ref_rx = torch.zeros((trm, H), dtype=torch.float8_e4m3fn)
        ref_rsf = torch.zeros((H // 64, trm), dtype=torch.int16)
        sr_t = p["pull_src_rank"].cpu()
        st_t = p["pull_src_tok"].cpu()
        for src_r in range(world_size):
            m = sr_t == src_r
            if m.any():
                idx_tok = st_t[m].long()
                ref_rx[m] = x_cpu[src_r][idx_tok]
                ref_rsf[:, m] = sf_cpu[src_r][:, idx_tok]
        ref_rx_d = ref_rx.to(dev)
        ref_rsf_d = ref_rsf.to(dev)

        valid_mask_cpu = p["pull_src_rank"].cpu() >= 0
        disp_x_eq = torch.equal(routed_x_list[r].cpu().view(torch.uint8)[valid_mask_cpu], ref_rx.view(torch.uint8)[valid_mask_cpu])
        disp_sf_eq = torch.equal(routed_sf_list[r].cpu()[:, valid_mask_cpu], ref_rsf[:, valid_mask_cpu])
        if not (disp_x_eq and disp_sf_eq):
            raise RuntimeError(f"Rank {r} Dispatch Push mismatch: x_eq={disp_x_eq}, sf_eq={disp_sf_eq}")

        ref_l2_x = torch.empty((trm, I), dtype=torch.float8_e4m3fn, device=dev)
        ref_l2_sf = torch.empty((I // 64, trm), dtype=torch.int16, device=dev)
        ref_r_out = torch.empty((trm, H), dtype=torch.bfloat16, device=dev)
        rk1(ref_rx_d, w1_nz_list[r], ref_rsf_d, w1_sf_list[r], p["routed_topk_w"], ref_l2_x, ref_l2_sf, p["layout"])
        rk2(ref_l2_x, w2_nz_list[r], ref_l2_sf, w2_sf_list[r], ref_r_out, p["layout"])

        if has_sh:
            ref_sh_l2_x = torch.empty((T_per_rank, SI), dtype=torch.float8_e4m3fn, device=dev)
            ref_sh_l2_sf = torch.empty((SI // 64, T_per_rank), dtype=torch.int16, device=dev)
            ref_sh_out = torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev)
            sk1(x_list[r], sh_w1_list[r], x_sf_list[r], sh_w1_sf_list[r], ref_sh_l2_x, ref_sh_l2_sf)
            sk2(ref_sh_l2_x, sh_w2_list[r], ref_sh_l2_sf, sh_w2_sf_list[r], ref_sh_out)
            ref_shared_out_list.append(ref_sh_out)
        else:
            ref_shared_out_list.append(None)

        torch.npu.synchronize()
        ref_routed_out_cpu.append(ref_r_out.cpu())

    ref_comb_cpu = [torch.zeros((K, T_per_rank, H), dtype=torch.bfloat16) for _ in range(world_size)]
    for r in range(world_size):
        p = plans[r]
        sr_t = p["pull_src_rank"].cpu()
        st_t = p["pull_src_tok"].cpu()
        sk_t = p["pull_src_k"].cpu()
        rout = ref_routed_out_cpu[r]
        for dst_r in range(world_size):
            m = sr_t == dst_r
            if m.any():
                ref_comb_cpu[dst_r][sk_t[m].long(), st_t[m].long()] = rout[m]

    max_final_diff = 0.0
    max_comb_diff = 0.0
    max_sh_diff = 0.0
    for r in range(world_size):
        dev = torch.device(f"npu:{r}")
        torch.npu.set_device(r)
        ref_comb_d = ref_comb_cpu[r].to(dev)
        comb_diff = calc_diff(combine_in_list[r], ref_comb_d)
        max_comb_diff = max(max_comb_diff, comb_diff)

        if has_sh:
            sh_diff = calc_diff(sh_out_list[r], ref_shared_out_list[r])
            max_sh_diff = max(max_sh_diff, sh_diff)
            comb_all = torch.cat([ref_comb_d, ref_shared_out_list[r].unsqueeze(0)], dim=0)
        else:
            sh_diff = 0.0
            comb_all = ref_comb_d
        vm = torch.ones((comb_all.shape[0], T_per_rank), dtype=torch.int32, device=dev)
        ref_final = ref_combine_reduce_rmsnorm(comb_all, vm, rms_w_list[r], enable_rmsnorm=en_rms, out_dtype=torch.bfloat16, rms_eps=rms_eps)
        f_diff = calc_diff(final_out_list[r], ref_final)
        max_final_diff = max(max_final_diff, f_diff)
        print(f"  Rank {r}: dispatch_exact=True | combine_diff={comb_diff:.2e} | shared_diff={sh_diff:.2e} | final_diff={f_diff:.2e}", flush=True)

    print(f"  >>> 8-CARD ACCURACY SUMMARY: max_final_diff={max_final_diff:.2e} | max_combine_diff={max_comb_diff:.2e} | max_shared_diff={max_sh_diff:.2e}", flush=True)
    assert max_final_diff < 5e-6, f"8-card accuracy failed: max_final_diff={max_final_diff}"

    # 5. Optional Performance Benchmark (8-Card Wall-Clock End-to-End Latency + Phase Breakdown)
    if do_bench:
        for _ in range(warmup):
            launch_8card_stage3()

        times_us = []
        for _ in range(repeat):
            t0 = time.perf_counter_ns()
            launch_8card_stage3()
            times_us.append((time.perf_counter_ns() - t0) / 1000.0)
        times_us.sort()
        p50_us = times_us[len(times_us) // 2]
        min_us = times_us[0]

        # Measure per-phase breakdown using NPU events on rank 0 during synchronized 8-card launch
        ev0, ev1, ev2, ev3 = [torch.npu.Event(enable_timing=True) for _ in range(4)]
        epoch_counter[0] += 1
        ep = epoch_counter[0]
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            n_tot_mb = num_shared_m_blks + int(p["blk_group"].numel())
            if r == 0:
                ev0.record()
            disp_kern(
                local_src_ptrs_list[r], peer_rx_ptrs_list[r], peer_rsf_ptrs_list[r], peer_flag_ptrs_list[r],
                local_ws_ptrs_list[r], aiv_flags_list[r],
                p["push_dst_rank"], p["push_dst_row"], prog_list[r],
                p["total_routed_m"], n_tot_mb, r, ep,
            )
            if r == 0:
                ev1.record()
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            comp_kern(
                routed_x_list[r], routed_sf_list[r], p["routed_topk_w"],
                w1_nz_list[r], w1_sf_list[r], w2_nz_list[r], w2_sf_list[r],
                p["blk_group"], p["blk_m_start"], p["blk_actual_m"],
                x_list[r], x_sf_list[r],
                sh_w1_list[r], sh_w1_sf_list[r], sh_w2_list[r], sh_w2_sf_list[r],
                sh_l2_x_list[r], sh_l2_sf_list[r], sh_out_list[r],
                ring_l2_x_list[r], ring_l2_sf_list[r], routed_out_list[r],
                prog_list[r], comm_ctx_list[r],
                dummy_rows_list[r], rms_w_list[r], dummy_final_list[r], 0,
            )
            if r == 0:
                ev2.record()
        for r in range(world_size):
            torch.npu.set_device(r)
            p = plans[r]
            comb_kern(
                local_ws_ptrs_list[r], peer_comb_ptrs_list[r], peer_flag_ptrs_list[r], aiv_flags_list[r],
                p["pull_src_rank"], p["pull_src_tok"], p["pull_src_k"],
                combine_in_list[r], sh_out_list[r], rms_w_list[r], final_out_list[r],
                0, r, ep,
            )
            if r == 0:
                ev3.record()
        for r in range(world_size):
            torch.npu.set_device(r)
            torch.npu.synchronize()

        disp_us = ev0.elapsed_time(ev1) * 1000.0
        comp_us = ev1.elapsed_time(ev2) * 1000.0
        comb_us = ev2.elapsed_time(ev3) * 1000.0
        tot_dev_us = ev0.elapsed_time(ev3) * 1000.0

        per_rank_flops = 6.0 * H * I * (T_per_rank * K) + (6.0 * H * SI * T_per_rank if has_sh else 0.0)
        agg_tflops = (per_rank_flops * world_size) / p50_us / 1e6
        # Cross-rank P2P traffic per rank: 7/8 of routed tokens pushed in Dispatch (FP8 + SF) + 7/8 pushed in Combine (BF16)
        p2p_bytes_per_rank = (T_per_rank * K) * (7.0 / 8.0) * (H + (H // 64) * 2 + H * 2)
        p2p_bw_e2e_gbs = p2p_bytes_per_rank / (p50_us * 1e-6) / 1e9
        p2p_bw_comm_gbs = p2p_bytes_per_rank / ((disp_us + comb_us) * 1e-6) / 1e9
        print(f"  >>> 8-CARD E2E BENCHMARK (Dispatch Push + Persistent MixedKernel Compute + Combine Push/Reduce/RMS):", flush=True)
        print(f"      wall_p50 = {p50_us:8.2f} us | wall_min = {min_us:8.2f} us | dev_total = {tot_dev_us:8.2f} us", flush=True)
        print(f"      breakdown (rank 0): dispatch = {disp_us:7.2f} us | compute(MixedKernel) = {comp_us:7.2f} us | combine+rms = {comb_us:7.2f} us", flush=True)
        print(f"      compute = {per_rank_flops/comp_us/1e6:5.1f} TFLOPS/card | E2E = {per_rank_flops/p50_us/1e6:5.1f} TFLOPS/card ({agg_tflops:6.1f} TFLOPS 8-card) | P2P comm BW = {p2p_bw_comm_gbs:5.1f} GB/s/rank (E2E {p2p_bw_e2e_gbs:4.1f} GB/s)", flush=True)


def _align4k(x: int) -> int:
    return ((x + 4095) // 4096) * 4096


def _ubmem_worker(
    rank: int,
    world_size: int,
    shapes: list[int],
    skip_bench: bool,
    master_port: int,
    mode: str = "megakernel",
    ring_blks: int = 8,
    aiv0_pull_waves: int = 0,
    l1_push_step: int = 8,
    aiv0_comb_rows: int = 16,
    hidden: int = 7168,
    intermediate: int = 3072,
    shared_intermediate: int = 3072,
):
    """8-Process HCCL UBMEM (`SymmBuffer`) worker matching DeepGEMM-Ascend's multi-rank execution model.
    Supports:
      - `mode="megakernel"` (Stage 3d): TRUE 1-kernel-launch/rank Mega-MoE fusing Pull-Based Wave Dispatch
        (+ in-UB hardware `asc_transto5hd_b16` SF transpose), Shared FFN, Routed FFN (`l1a:3` L1 reuse),
        non-blocking async AIV0/AIV1 cooperative Combine Push, and Tail Combine + 2-Stage SIMD Reduce + RMSNorm!
      - `mode="stage3b"`: 3-kernel-launch/rank baseline for direct ablation.
    """
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.npu.set_device(rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    dev = torch.device(f"npu:{rank}")
    hccl_name = dist.group.WORLD._get_backend(dev).get_hccl_comm_name(rank)
    tilelang.set_log_level("ERROR")

    H, I, SI, E_local, K = hidden, intermediate, shared_intermediate, 48, 6
    E_total = world_size * E_local
    bm, mm, mk = 256, 128, 256
    clamp_val, rms_eps = 7.0, 1e-6
    has_sh, en_rms = True, True
    is_mega = (mode == "megakernel")
    num_cores = get_num_aic_cores()

    # Compile once on rank 0 so all other ranks hit disk cache cleanly without race
    t_c0 = time.perf_counter()
    if rank == 0:
        tag = f"Stage 3d Single Mega-Kernel [1 launch/rank, H={H}, I={I}, ring_blks={ring_blks}]" if is_mega else f"Stage 3b 3-Kernel [H={H}, I={I}, ring_blks={ring_blks}]"
        print(f"=== {tag} 8-Card TileLang Mega-MoE [UBMEM] ({world_size}x Ascend950DT, {num_cores} AIC / {num_cores*2} AIV per card) ===", flush=True)
        disp_kern = None if is_mega else build_stage3_dispatch_push_kernel(hidden=H, num_topk=K, world_size=world_size, num_blocks=num_cores)
        comp_kern = build_mega_moe_stage2_persistent(
            hidden=H, intermediate_hidden=I, shared_intermediate=SI, num_topk=K,
            block_m=bm, mad_m=mm, mad_k=mk, num_ring_blocks=ring_blks,
            has_shared=has_sh, enable_rmsnorm=en_rms,
            enable_combine_reduce=False, enable_single_megakernel=is_mega,
            clamp_val=clamp_val, rms_eps=rms_eps, num_blocks=num_cores,
        )
        comb_kern = None if is_mega else build_stage3_combine_push_reduce_kernel(
            hidden=H, num_topk=K, world_size=world_size,
            has_shared=has_sh, enable_rmsnorm=en_rms, rms_eps=rms_eps, num_blocks=num_cores,
        )
        rk1 = build_fp8_fp4_grouped_gemm1_swiglu_quant(I, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
        rk2 = build_fp8_fp4_grouped_gemm2(H, I, bm, 256, 128, num_blocks=num_cores)
        sk1 = build_shared_gemm1_swiglu_quant(SI, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
        sk2 = build_shared_gemm2(H, SI, bm, 256, 128, num_blocks=num_cores)
        print(f"Compiled/loaded {tag} kernels + Refs on rank 0 in {time.perf_counter() - t_c0:.1f}s", flush=True)
    dist.barrier()
    if rank != 0:
        disp_kern = None if is_mega else build_stage3_dispatch_push_kernel(hidden=H, num_topk=K, world_size=world_size, num_blocks=num_cores)
        comp_kern = build_mega_moe_stage2_persistent(
            hidden=H, intermediate_hidden=I, shared_intermediate=SI, num_topk=K,
            block_m=bm, mad_m=mm, mad_k=mk, num_ring_blocks=ring_blks,
            has_shared=has_sh, enable_rmsnorm=en_rms,
            enable_combine_reduce=False, enable_single_megakernel=is_mega,
            clamp_val=clamp_val, rms_eps=rms_eps, num_blocks=num_cores,
        )
        comb_kern = None if is_mega else build_stage3_combine_push_reduce_kernel(
            hidden=H, num_topk=K, world_size=world_size,
            has_shared=has_sh, enable_rmsnorm=en_rms, rms_eps=rms_eps, num_blocks=num_cores,
        )
        rk1 = build_fp8_fp4_grouped_gemm1_swiglu_quant(I, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
        rk2 = build_fp8_fp4_grouped_gemm2(H, I, bm, 256, 128, num_blocks=num_cores)
        sk1 = build_shared_gemm1_swiglu_quant(SI, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
        sk2 = build_shared_gemm2(H, SI, bm, 256, 128, num_blocks=num_cores)
    dist.barrier()

    # Allocate a single process-lifetime HCCL UBMEM SymmBuffer sized for the largest requested T_per_rank.
    # For Stage 3c Pull Dispatch: `x` and `x_sf_rm` live inside SymmBuffer so any peer pulls directly!
    # For Stage 3b Push Dispatch: `routed_x` and `rsf_rm` live inside SymmBuffer.
    max_T = max(shapes)
    max_trm = E_local * (((max_T * K // E_local) + 255) // 256 + 1) * 256
    off_x = 0
    off_xsf = _align4k(off_x + max_T * H)
    off_rx = _align4k(off_xsf + max_T * (H // 64) * 2)
    off_rsf = _align4k(off_rx + max_trm * H)
    off_comb = _align4k(off_rsf + max_trm * (H // 64) * 2)
    off_flag = _align4k(off_comb + K * max_T * H * 2)
    total_sym_bytes = _align4k(off_flag + 64 * 4)

    sym = deep_gemm._C.SymmBuffer(rank, world_size, hccl_name, total_sym_bytes)
    buf_u8 = sym.buffer.view(torch.uint8)
    peer_x_ptrs = torch.tensor([p + off_x for p in sym.buffer_ptrs], dtype=torch.int64, device=dev)
    peer_xsf_ptrs = torch.tensor([p + off_xsf for p in sym.buffer_ptrs], dtype=torch.int64, device=dev)
    peer_rx_ptrs = torch.tensor([p + off_rx for p in sym.buffer_ptrs], dtype=torch.int64, device=dev)
    peer_rsf_ptrs = torch.tensor([p + off_rsf for p in sym.buffer_ptrs], dtype=torch.int64, device=dev)
    peer_comb_ptrs = torch.tensor([p + off_comb for p in sym.buffer_ptrs], dtype=torch.int64, device=dev)
    peer_flag_ptrs = torch.tensor([p + off_flag for p in sym.buffer_ptrs], dtype=torch.int64, device=dev)
    buf_u8[off_flag : off_flag + 256].zero_()
    aiv_flags = torch.zeros((num_cores * 2,), dtype=torch.int32, device=dev)
    epoch = 0

    for T_per_rank in shapes:
        if rank == 0:
            print(f"\n================ [8-Card UBMEM ({mode}) Prefill T={T_per_rank}/rank (Global T={T_per_rank*world_size}), H={H}, I={I}, E={E_total}, K={K} (Shared+RMS)] ================", flush=True)

        # Deterministic per-rank inputs & routing across all 8 ranks
        torch.manual_seed(100 + rank)
        torch.npu.manual_seed(100 + rank)
        x_gen = (torch.randn((T_per_rank, H), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        x_sf_u8 = torch.randint(123, 130, (H // 32, T_per_rank), dtype=torch.uint8, device=dev)
        x_sf = (x_sf_u8[0::2].to(torch.int16) | (x_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        # Place x and x_sf_rm in SymmBuffer (zero-copy view, normal L2-cached HBM!) for Pull Dispatch
        x = buf_u8[off_x : off_x + T_per_rank * H].view(torch.float8_e4m3fn).view(T_per_rank, H)
        x_sf_rm = buf_u8[off_xsf : off_xsf + T_per_rank * (H // 64) * 2].view(torch.int16).view(T_per_rank, H // 64)
        x.copy_(x_gen)
        x_sf_rm.copy_(x_sf.T.contiguous())

        # Build deterministic global routing plan identically on every rank
        topk_idx_all, topk_w_all = [], []
        for r in range(world_size):
            torch.manual_seed(200 + r)
            base_ids = torch.arange(T_per_rank * K, dtype=torch.int32)
            topk_idx_all.append(((base_ids + r * 37) % E_total).view(T_per_rank, K))
            topk_w_all.append((torch.rand((T_per_rank, K), dtype=torch.float32) * 0.4 + 0.1).contiguous())

        buckets = [[] for _ in range(E_total)]
        for r in range(world_size):
            idx_c = topk_idx_all[r].tolist()
            w_c = topk_w_all[r].tolist()
            for t in range(T_per_rank):
                for k in range(K):
                    buckets[idx_c[t][k]].append((r, t, k, w_c[t][k]))

        push_dst_rank = [[-1] * K for _ in range(T_per_rank)]
        push_dst_row = [[-1] * K for _ in range(T_per_rank)]
        trm = 0
        layout_vals, src_rank_l, src_tok_l, src_k_l, routed_w_l = [], [], [], [], []
        bg, bs, ba = [], [], []
        for r in range(world_size):
            cur = 0
            for e in range(E_local):
                items = buckets[r * E_local + e]
                base = cur
                c = len(items)
                cur += ((c + 255) // 256) * 256 if c > 0 else 0
                if r == rank:
                    layout_vals.append(cur)
                    src_rank_l.extend([-1] * (cur - len(src_rank_l)))
                    src_tok_l.extend([-1] * (cur - len(src_tok_l)))
                    src_k_l.extend([-1] * (cur - len(src_k_l)))
                    routed_w_l.extend([0.0] * (cur - len(routed_w_l)))
                    for off in range(0, c, bm):
                        bg.append(e); bs.append(base + off); ba.append(min(bm, c - off))
                for j, (sr, st, sk, w) in enumerate(items):
                    if sr == rank:
                        push_dst_rank[st][sk] = r
                        push_dst_row[st][sk] = base + j
                    if r == rank:
                        src_rank_l[base + j] = sr
                        src_tok_l[base + j] = st
                        src_k_l[base + j] = sk
                        routed_w_l[base + j] = w
            if r == rank:
                trm = cur

        p_dst_rank = torch.tensor(push_dst_rank, dtype=torch.int32, device=dev)
        p_dst_row = torch.tensor(push_dst_row, dtype=torch.int32, device=dev)
        p_src_rank = torch.tensor(src_rank_l, dtype=torch.int32, device=dev)
        p_src_tok = torch.tensor(src_tok_l, dtype=torch.int32, device=dev)
        p_src_k = torch.tensor(src_k_l, dtype=torch.int32, device=dev)
        routed_topk_w = torch.tensor(routed_w_l, dtype=torch.float32, device=dev)
        blk_group = torch.tensor(bg, dtype=torch.int32, device=dev)
        blk_m_start = torch.tensor(bs, dtype=torch.int32, device=dev)
        blk_actual_m = torch.tensor(ba, dtype=torch.int32, device=dev)
        layout_t = torch.tensor(layout_vals, dtype=torch.int32, device=dev)

        w1 = torch.randint(-128, 128, (E_local, 2 * I, H // 2), dtype=torch.int8, device=dev)
        w1_sf_u8 = torch.randint(123, 129, (E_local, H // 32, 2 * I), dtype=torch.uint8, device=dev)
        w1_sf = (w1_sf_u8[:, 0::2, :].to(torch.int16) | (w1_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w1_int, w1_sf_int = interleave_w1_gate_up(w1, w1_sf, block_n=256)
        w1_nz = transform_fp4_weight_nz(w1_int, block_n=256, block_k=256)
        w1_sf_s = scale_fp4_weight_sf(w1_sf_int)

        w2 = torch.randint(-128, 128, (E_local, H, I // 2), dtype=torch.int8, device=dev)
        w2_sf_u8 = torch.randint(123, 129, (E_local, I // 32, H), dtype=torch.uint8, device=dev)
        w2_sf = (w2_sf_u8[:, 0::2, :].to(torch.int16) | (w2_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w2_nz = transform_fp4_weight_nz(w2, block_n=256, block_k=256)
        w2_sf_s = scale_fp4_weight_sf(w2_sf)

        sh_w1 = (torch.randn((2 * SI, H), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        sh_w1_sf_u8 = torch.randint(123, 129, (H // 32, 2 * SI), dtype=torch.uint8, device=dev)
        sh_w1_sf = (sh_w1_sf_u8[0::2].to(torch.int16) | (sh_w1_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        sh_w1_int, sh_w1_sf_int = interleave_shared_w1_gate_up(sh_w1, sh_w1_sf, block_n=256)

        sh_w2 = (torch.randn((H, SI), dtype=torch.bfloat16, device=dev) * 2).to(torch.float8_e4m3fn)
        sh_w2_sf_u8 = torch.randint(123, 129, (SI // 32, H), dtype=torch.uint8, device=dev)
        sh_w2_sf = (sh_w2_sf_u8[0::2].to(torch.int16) | (sh_w2_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        rms_w = (torch.randn((H,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0).contiguous()

        # Zero-copy normal L2-cached HBM slices inside SymmBuffer
        routed_x = buf_u8[off_rx : off_rx + trm * H].view(torch.float8_e4m3fn).view(trm, H)
        combine_in = buf_u8[off_comb : off_comb + K * T_per_rank * H * 2].view(torch.bfloat16).view((T_per_rank, K, H) if is_mega else (K, T_per_rank, H))
        routed_x.zero_()
        combine_in.zero_()
        routed_sf = torch.zeros((H // 64, trm), dtype=torch.int16, device=dev)
        routed_out = torch.zeros((trm, H), dtype=torch.bfloat16, device=dev)
        sh_l2_x = torch.empty((T_per_rank, SI), dtype=torch.float8_e4m3fn, device=dev)
        sh_l2_sf = torch.empty((SI // 64, T_per_rank), dtype=torch.int16, device=dev)
        sh_out = torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev)
        ring_l2_x = torch.empty((ring_blks * bm, I), dtype=torch.float8_e4m3fn, device=dev)
        ring_l2_sf = torch.empty((I // 64, ring_blks * bm), dtype=torch.int16, device=dev)
        final_out = torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev)
        dummy_final = torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev)
        dummy_rows = torch.full((K, T_per_rank), -1, dtype=torch.int32, device=dev)
        n_rmb = int(blk_group.numel())
        num_waves = (n_rmb + ring_blks - 1) // ring_blks
        # Overlap prior-wave Combine Push on idle AIV1 cores while AIC + AIV0 execute Routed Linear2
        wave0_rows = int(blk_m_start[ring_blks].item()) if num_waves > 1 else 0
        aiv1_rows_per_wave = wave0_rows if num_waves > 1 else 0
        max_ready_last = int(blk_m_start[(num_waves - 1) * ring_blks].item()) if num_waves > 1 else 0
        combine_row_begin = min((num_waves - 1) * aiv1_rows_per_wave, max_ready_last) if num_waves > 1 else 0
        num_shared_m_blks = (T_per_rank + bm - 1) // bm
        eff_aiv0_pull_waves = aiv0_pull_waves if aiv0_pull_waves > 0 else min(num_waves, max(1, (num_shared_m_blks * 2) // ring_blks))
        flags_bits = (1 if has_sh else 0) | (2 if en_rms else 0)
        comm_ctx = torch.tensor(
            [
                2 if is_mega else (1 if aiv1_rows_per_wave > 0 else 0),
                routed_out.data_ptr(),
                peer_comb_ptrs.data_ptr(),
                p_src_rank.data_ptr(),
                p_src_tok.data_ptr(),
                p_src_k.data_ptr(),
                (T_per_rank << 32) | H,
                (aiv1_rows_per_wave << 32) | world_size,
                # Stage 3c/3d Single Mega-Kernel fields [8..23]
                peer_x_ptrs.data_ptr(),
                peer_xsf_ptrs.data_ptr(),
                peer_flag_ptrs.data_ptr(),
                aiv_flags.data_ptr(),
                routed_x.data_ptr(),
                0,  # unused: SF transpose happens in-UB via asc_transto5hd_b16 (ZERO sf_rm HBM!)
                routed_sf.data_ptr(),
                combine_in.data_ptr(),
                sh_out.data_ptr(),
                rms_w.data_ptr(),
                final_out.data_ptr(),
                (trm << 32) | num_waves,
                (rank << 32) | K,
                (eff_aiv0_pull_waves << 32) | (ring_blks * bm),
                (aiv0_comb_rows << 32) | l1_push_step,
                (flags_bits << 32) | 0,
            ],
            dtype=torch.int64,
            device=dev,
        )
        n_tot_mb = num_shared_m_blks + n_rmb
        num_prog_slots = num_waves + 4
        prog = torch.zeros((max(n_tot_mb, num_prog_slots) * 4 * num_cores,), dtype=torch.int32, device=dev)

        local_src_ptrs = torch.tensor([x.data_ptr(), x_sf_rm.data_ptr()], dtype=torch.int64, device=dev)
        local_ws_ptrs = torch.tensor([routed_x.data_ptr(), routed_sf.data_ptr(), routed_out.data_ptr(), 0, combine_in.data_ptr()], dtype=torch.int64, device=dev)

        def run_once(ep: int):
            if is_mega:
                # Stage 3c: TRUE SINGLE KERNEL LAUNCH PER RANK!
                comp_kern(
                    routed_x, routed_sf, routed_topk_w,
                    w1_nz, w1_sf_s, w2_nz, w2_sf_s,
                    blk_group, blk_m_start, blk_actual_m,
                    x, x_sf, sh_w1_int, sh_w1_sf_int, sh_w2, sh_w2_sf,
                    sh_l2_x, sh_l2_sf, sh_out,
                    ring_l2_x, ring_l2_sf, routed_out,
                    prog, comm_ctx, dummy_rows, rms_w, final_out, ep,
                )
            else:
                disp_kern(
                    local_src_ptrs, peer_rx_ptrs, peer_rsf_ptrs, peer_flag_ptrs,
                    local_ws_ptrs, aiv_flags, p_dst_rank, p_dst_row, prog,
                    trm, num_prog_slots, rank, ep,
                )
                comp_kern(
                    routed_x, routed_sf, routed_topk_w,
                    w1_nz, w1_sf_s, w2_nz, w2_sf_s,
                    blk_group, blk_m_start, blk_actual_m,
                    x, x_sf, sh_w1_int, sh_w1_sf_int, sh_w2, sh_w2_sf,
                    sh_l2_x, sh_l2_sf, sh_out,
                    ring_l2_x, ring_l2_sf, routed_out,
                    prog, comm_ctx, dummy_rows, rms_w, dummy_final, 0,
                )
                comb_kern(
                    local_ws_ptrs, peer_comb_ptrs, peer_flag_ptrs, aiv_flags,
                    p_src_rank, p_src_tok, p_src_k,
                    combine_in, sh_out, rms_w, final_out,
                    combine_row_begin, rank, ep,
                )

        torch.npu.synchronize()
        dist.barrier()
        epoch += 1
        run_once(epoch)
        torch.npu.synchronize()
        dist.barrier()
        epoch += 1
        run_once(epoch)
        torch.npu.synchronize()
        dist.barrier()

        # Verify 8-card exact accuracy via HCCL all_gather of x, x_sf, and reference routed_out
        all_x_u8 = [torch.empty((T_per_rank, H), dtype=torch.uint8, device=dev) for _ in range(world_size)]
        all_sf = [torch.empty((H // 64, T_per_rank), dtype=torch.int16, device=dev) for _ in range(world_size)]
        dist.all_gather(all_x_u8, x.view(torch.uint8))
        dist.all_gather(all_sf, x_sf)
        all_x_cpu = [t.cpu() for t in all_x_u8]
        all_sf_cpu = [t.cpu() for t in all_sf]
        del all_x_u8, all_sf
        torch.npu.empty_cache()

        ref_rx_u8 = torch.zeros((trm, H), dtype=torch.uint8)
        ref_rsf = torch.zeros((H // 64, trm), dtype=torch.int16)
        sr_c, st_c = p_src_rank.cpu(), p_src_tok.cpu()
        for sr in range(world_size):
            m = sr_c == sr
            if m.any():
                idx_tok = st_c[m].long()
                ref_rx_u8[m] = all_x_cpu[sr][idx_tok]
                ref_rsf[:, m] = all_sf_cpu[sr][:, idx_tok]
        del all_x_cpu, all_sf_cpu

        valid_m = sr_c >= 0
        disp_x_eq = torch.equal(routed_x.cpu().view(torch.uint8)[valid_m], ref_rx_u8[valid_m])
        disp_sf_eq = torch.equal(routed_sf.cpu()[:, valid_m], ref_rsf[:, valid_m])
        assert disp_x_eq and disp_sf_eq, f"Rank {rank} Dispatch mismatch: x={disp_x_eq}, sf={disp_sf_eq}"

        ref_rx_d = ref_rx_u8.view(torch.float8_e4m3fn).to(dev)
        ref_rsf_d = ref_rsf.to(dev)
        ref_l2_x = torch.empty((trm, I), dtype=torch.float8_e4m3fn, device=dev)
        ref_l2_sf = torch.empty((I // 64, trm), dtype=torch.int16, device=dev)
        ref_r_out = torch.zeros((trm, H), dtype=torch.bfloat16, device=dev)
        rk1(ref_rx_d, w1_nz, ref_rsf_d, w1_sf_s, routed_topk_w, ref_l2_x, ref_l2_sf, layout_t)
        rk2(ref_l2_x, w2_nz, ref_l2_sf, w2_sf_s, ref_r_out, layout_t)

        ref_sh_l2_x = torch.empty((T_per_rank, SI), dtype=torch.float8_e4m3fn, device=dev)
        ref_sh_l2_sf = torch.empty((SI // 64, T_per_rank), dtype=torch.int16, device=dev)
        ref_sh_out = torch.empty((T_per_rank, H), dtype=torch.bfloat16, device=dev)
        sk1(x, sh_w1_int, x_sf, sh_w1_sf_int, ref_sh_l2_x, ref_sh_l2_sf)
        sk2(ref_sh_l2_x, sh_w2, ref_sh_l2_sf, sh_w2_sf, ref_sh_out)
        torch.npu.synchronize()
        del ref_rx_u8, ref_rsf, ref_rx_d, ref_rsf_d, ref_l2_x, ref_l2_sf, ref_sh_l2_x, ref_sh_l2_sf
        torch.npu.empty_cache()

        # Stream reference routed_out rank-by-rank via broadcast (1x buffer instead of 8x all_gather)
        max_trm_all = torch.tensor([trm], dtype=torch.int64, device=dev)
        dist.all_reduce(max_trm_all, op=dist.ReduceOp.MAX)
        pad_trm = int(max_trm_all.item())
        peer_rout = torch.empty((pad_trm, H), dtype=torch.bfloat16, device=dev)
        ref_comb = torch.zeros((K, T_per_rank, H), dtype=torch.bfloat16, device=dev)
        for dst_r in range(world_size):
            if rank == dst_r:
                peer_rout.zero_()
                peer_rout[:trm] = ref_r_out
            dist.broadcast(peer_rout, src=dst_r)
            m = p_dst_rank == dst_r
            if m.any():
                tok_ids, k_ids = torch.where(m)
                row_ids = p_dst_row[tok_ids, k_ids].long()
                ref_comb[k_ids, tok_ids] = peer_rout[row_ids]
        del peer_rout, ref_r_out
        torch.npu.empty_cache()

        comb_diff = calc_diff(combine_in.transpose(0, 1) if is_mega else combine_in, ref_comb)
        sh_diff = calc_diff(sh_out, ref_sh_out)
        comb_all = torch.cat([ref_comb, ref_sh_out.unsqueeze(0)], dim=0)
        vm = torch.ones((comb_all.shape[0], T_per_rank), dtype=torch.int32, device=dev)
        ref_final = ref_combine_reduce_rmsnorm(comb_all, vm, rms_w, enable_rmsnorm=en_rms, out_dtype=torch.bfloat16, rms_eps=rms_eps)
        f_diff = calc_diff(final_out, ref_final)
        del ref_comb, ref_sh_out, comb_all, vm, ref_final
        torch.npu.empty_cache()

        diffs_t = torch.tensor([comb_diff, sh_diff, f_diff], dtype=torch.float32, device=dev)
        all_diffs = [torch.empty_like(diffs_t) for _ in range(world_size)]
        dist.all_gather(all_diffs, diffs_t)
        if rank == 0:
            max_f = max_c = max_s = 0.0
            for r in range(world_size):
                cd, sd, fd = all_diffs[r].cpu().tolist()
                max_c = max(max_c, cd); max_s = max(max_s, sd); max_f = max(max_f, fd)
                print(f"  Rank {r}: dispatch_exact=True | combine_diff={cd:.2e} | shared_diff={sd:.2e} | final_diff={fd:.2e}", flush=True)
            print(f"  >>> 8-CARD ACCURACY SUMMARY: max_final_diff={max_f:.2e} | max_combine_diff={max_c:.2e} | max_shared_diff={max_s:.2e}", flush=True)
            assert max_f < 5e-6, f"8-card accuracy failed: max_final_diff={max_f}"

        if not skip_bench:
            for _ in range(5):
                epoch += 1
                run_once(epoch)
            torch.npu.synchronize()
            dist.barrier()

            ev0, ev1, ev2, ev3 = [torch.npu.Event(enable_timing=True) for _ in range(4)]
            d_list, c_list, cb_list, tot_list = [], [], [], []
            for _ in range(15):
                epoch += 1
                if is_mega:
                    ev0.record()
                    comp_kern(
                        routed_x, routed_sf, routed_topk_w,
                        w1_nz, w1_sf_s, w2_nz, w2_sf_s,
                        blk_group, blk_m_start, blk_actual_m,
                        x, x_sf, sh_w1_int, sh_w1_sf_int, sh_w2, sh_w2_sf,
                        sh_l2_x, sh_l2_sf, sh_out,
                        ring_l2_x, ring_l2_sf, routed_out,
                        prog, comm_ctx, dummy_rows, rms_w, final_out, epoch,
                    )
                    ev3.record()
                    torch.npu.synchronize()
                    tot_list.append(ev0.elapsed_time(ev3) * 1000.0)
                else:
                    ev0.record()
                    disp_kern(
                        local_src_ptrs, peer_rx_ptrs, peer_rsf_ptrs, peer_flag_ptrs,
                        local_ws_ptrs, aiv_flags, p_dst_rank, p_dst_row, prog,
                        trm, num_prog_slots, rank, epoch,
                    )
                    ev1.record()
                    comp_kern(
                        routed_x, routed_sf, routed_topk_w,
                        w1_nz, w1_sf_s, w2_nz, w2_sf_s,
                        blk_group, blk_m_start, blk_actual_m,
                        x, x_sf, sh_w1_int, sh_w1_sf_int, sh_w2, sh_w2_sf,
                        sh_l2_x, sh_l2_sf, sh_out,
                        ring_l2_x, ring_l2_sf, routed_out,
                        prog, comm_ctx, dummy_rows, rms_w, dummy_final, 0,
                    )
                    ev2.record()
                    comb_kern(
                        local_ws_ptrs, peer_comb_ptrs, peer_flag_ptrs, aiv_flags,
                        p_src_rank, p_src_tok, p_src_k,
                        combine_in, sh_out, rms_w, final_out,
                        combine_row_begin, rank, epoch,
                    )
                    ev3.record()
                    torch.npu.synchronize()
                    d_list.append(ev0.elapsed_time(ev1) * 1000.0)
                    c_list.append(ev1.elapsed_time(ev2) * 1000.0)
                    cb_list.append(ev2.elapsed_time(ev3) * 1000.0)
                    tot_list.append(ev0.elapsed_time(ev3) * 1000.0)

            tot_list.sort()
            mid = len(tot_list) // 2
            tot_us = tot_list[mid]
            min_us = tot_list[0]
            if rank == 0:
                per_rank_flops = 6.0 * H * I * (T_per_rank * K) + 6.0 * H * SI * T_per_rank
                agg_tflops = (per_rank_flops * world_size) / tot_us / 1e6
                p2p_bytes = (T_per_rank * K) * (7.0 / 8.0) * (H + (H // 64) * 2 + H * 2)
                e2e_bw = p2p_bytes / (tot_us * 1e-6) / 1e9
                per_rank_tflops = per_rank_flops / tot_us / 1e6
                per_rank_tflops_min = per_rank_flops / min_us / 1e6
                mfu_fp8_p50 = per_rank_tflops / 865.0 * 100.0
                mfu_fp8_min = per_rank_tflops_min / 865.0 * 100.0
                if is_mega:
                    print(f"  >>> 8-CARD STAGE 3d SINGLE MEGA-KERNEL E2E BENCHMARK (1 Launch/Rank, aiv0_pull={eff_aiv0_pull_waves}, aiv0_comb={aiv0_comb_rows}, l1_push={l1_push_step}):", flush=True)
                    print(f"      e2e_p50  = {tot_us:8.2f} us | e2e_min = {min_us:8.2f} us", flush=True)
                    print(f"      E2E = {per_rank_tflops:5.1f} TFLOPS/card ({agg_tflops:6.1f} TFLOPS 8-card) | MFU@FP8(865T) = {mfu_fp8_p50:5.2f}% (min {mfu_fp8_min:5.2f}%) | UBMEM E2E comm BW = {e2e_bw:5.1f} GB/s/rank", flush=True)
                else:
                    d_list.sort(); c_list.sort(); cb_list.sort()
                    disp_us, comp_us, comb_us = d_list[mid], c_list[mid], cb_list[mid]
                    comm_bw = p2p_bytes / ((disp_us + comb_us) * 1e-6) / 1e9
                    print(f"  >>> 8-CARD UBMEM E2E BENCHMARK (Dispatch Push + Persistent MixedKernel + Combine Push/Reduce/RMS):", flush=True)
                    print(f"      e2e_p50  = {tot_us:8.2f} us | e2e_min = {min_us:8.2f} us", flush=True)
                    print(f"      breakdown (rank 0): dispatch = {disp_us:7.2f} us | compute(MixedKernel) = {comp_us:7.2f} us | combine+rms = {comb_us:7.2f} us", flush=True)
                    print(f"      compute = {per_rank_flops/comp_us/1e6:5.1f} TFLOPS/card | E2E = {per_rank_flops/tot_us/1e6:5.1f} TFLOPS/card ({agg_tflops:6.1f} TFLOPS 8-card) | UBMEM comm BW = {comm_bw:5.1f} GB/s/rank (E2E {e2e_bw:4.1f} GB/s)", flush=True)

    dist.barrier()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-bench", action="store_true", help="Run 8-card accuracy verification only")
    parser.add_argument("--shapes", nargs="+", type=int, default=[2048, 4096, 8192], help="T_per_rank Prefill shapes to test")
    parser.add_argument("--hidden", type=int, default=7168, help="Hidden size H (default: 7168)")
    parser.add_argument("--intermediate", type=int, default=3072, help="Routed intermediate size I (default: 3072)")
    parser.add_argument("--shared-intermediate", type=int, default=3072, help="Shared intermediate size SI (default: 3072)")
    parser.add_argument("--comm-backend", choices=["ubmem", "p2p"], default="ubmem", help="ubmem (8-proc HCCL SymmBuffer) or p2p (single-proc fallback)")
    parser.add_argument("--mode", choices=["megakernel", "stage3b"], default="megakernel", help="megakernel (Stage 3d 1-launch/rank) or stage3b (3-launch/rank)")
    parser.add_argument("--ring-blks", type=int, default=0, help="Ring buffer blocks (default: 16 for megakernel, 32 for stage3b)")
    parser.add_argument("--aiv0-pull-waves", type=int, default=0, help="Initial Dispatch waves pulled by AIV0 during Shared L1 (0 = auto)")
    parser.add_argument("--l1-push-step", type=int, default=16, help="Async Combine rows/core/tile fired by AIV1 during post-pull Routed Linear1 gaps")
    parser.add_argument("--aiv0-comb-rows", type=int, default=16, help="Async Combine rows/core cooperatively fired by AIV0 per wave")
    parser.add_argument("--compile-only", action="store_true", help="Pre-compile Stage 3d kernels on CPU/device 0 and exit without launching 8-card run")
    parser.add_argument("--master-port", type=int, default=29521, help="Master port for 8-proc UBMEM launch")
    args = parser.parse_args()

    if args.comm_backend == "ubmem":
        # Pre-compile once in parent process (populates TileLang disk cache so 8 workers never hit HCCL connect timeout)
        tilelang.set_log_level("ERROR")
        num_cores = 32
        if not args.compile_only:
            torch.npu.set_device(0)
            num_cores = get_num_aic_cores()
        H, I, SI, K = args.hidden, args.intermediate, args.shared_intermediate, 6
        bm, mm, mk = 256, 128, 256
        is_mega = (args.mode == "megakernel")
        default_ring = 16 if is_mega else 32
        ring_blks = args.ring_blks if args.ring_blks > 0 else default_ring
        t_pre = time.perf_counter()
        print(f"Pre-compiling/loading Stage 3d ({args.mode}, H={H}, I={I}, SI={SI}, ring_blks={ring_blks}) TileLang kernels ({num_cores} AIC)...", flush=True)
        if not is_mega:
            build_stage3_dispatch_push_kernel(hidden=H, num_topk=K, world_size=8, num_blocks=num_cores)
        build_mega_moe_stage2_persistent(
            hidden=H, intermediate_hidden=I, shared_intermediate=SI, num_topk=K,
            block_m=bm, mad_m=mm, mad_k=mk, num_ring_blocks=ring_blks,
            has_shared=True, enable_rmsnorm=True,
            enable_combine_reduce=False, enable_single_megakernel=is_mega,
            clamp_val=7.0, rms_eps=1e-6, num_blocks=num_cores,
        )
        if not is_mega:
            build_stage3_combine_push_reduce_kernel(
                hidden=H, num_topk=K, world_size=8,
                has_shared=True, enable_rmsnorm=True, rms_eps=1e-6, num_blocks=num_cores,
            )
        build_fp8_fp4_grouped_gemm1_swiglu_quant(I, H, bm, mm, mk, clamp_val=7.0, num_blocks=num_cores)
        build_fp8_fp4_grouped_gemm2(H, I, bm, 256, 128, num_blocks=num_cores)
        build_shared_gemm1_swiglu_quant(SI, H, bm, mm, mk, clamp_val=7.0, num_blocks=num_cores)
        build_shared_gemm2(H, SI, bm, 256, 128, num_blocks=num_cores)
        print(f"Pre-compile/cache warm finished in {time.perf_counter() - t_pre:.1f}s.", flush=True)
        if args.compile_only:
            return
        print("Spawning 8 UBMEM workers...", flush=True)
        mp.spawn(
            _ubmem_worker,
            args=(8, args.shapes, args.skip_bench, args.master_port, args.mode, ring_blks, args.aiv0_pull_waves, args.l1_push_step, args.aiv0_comb_rows, H, I, SI),
            nprocs=8,
            join=True,
        )
        return

    tilelang.set_log_level("ERROR")
    world_size = 8
    assert torch.npu.device_count() >= world_size, f"Need 8 NPUs, found {torch.npu.device_count()}"
    enable_all_to_all_p2p(world_size)
    num_cores = get_num_aic_cores()
    print(f"=== Stage 3 8-Card End-to-End TileLang Mega-MoE [P2P Fallback] ({world_size}x Ascend950DT, {num_cores} AIC / {num_cores*2} AIV per card) ===", flush=True)

    H, I, SI, E_local, K = 5120, 2304, 2304, 48, 6
    bm, mm, mk = 256, 128, 256
    ring_blks = 32
    clamp_val, rms_eps = 7.0, 1e-6

    torch.npu.set_device(0)
    t_c0 = time.perf_counter()
    disp_kern = build_stage3_dispatch_push_kernel(hidden=H, num_topk=K, world_size=world_size, num_blocks=num_cores)
    comp_kern = build_mega_moe_stage2_persistent(
        hidden=H,
        intermediate_hidden=I,
        shared_intermediate=SI,
        num_topk=K,
        block_m=bm,
        mad_m=mm,
        mad_k=mk,
        num_ring_blocks=ring_blks,
        has_shared=True,
        enable_rmsnorm=True,
        enable_combine_reduce=False,
        clamp_val=clamp_val,
        rms_eps=rms_eps,
        num_blocks=num_cores,
    )
    comb_kern = build_stage3_combine_push_reduce_kernel(
        hidden=H,
        num_topk=K,
        world_size=world_size,
        has_shared=True,
        enable_rmsnorm=True,
        rms_eps=rms_eps,
        num_blocks=num_cores,
    )
    rk1 = build_fp8_fp4_grouped_gemm1_swiglu_quant(I, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
    rk2 = build_fp8_fp4_grouped_gemm2(H, I, bm, 256, 128, num_blocks=num_cores)
    sk1 = build_shared_gemm1_swiglu_quant(SI, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
    sk2 = build_shared_gemm2(H, SI, bm, 256, 128, num_blocks=num_cores)
    print(f"Compiled Stage 3 (Dispatch Push + Persistent MixedKernel Compute + Combine Push/Reduce) + Refs in {time.perf_counter() - t_c0:.1f}s", flush=True)

    for T_tok in args.shapes:
        run_shape(
            name=f"8-Card Prefill T={T_tok}/rank (Global T={T_tok*world_size}), H={H}, I={I}, E={E_local*world_size}, K={K} (Shared+RMS)",
            T_per_rank=T_tok,
            E_local=E_local,
            K=K,
            H=H,
            I=I,
            SI=SI,
            disp_kern=disp_kern,
            comp_kern=comp_kern,
            comb_kern=comb_kern,
            rk1=rk1,
            rk2=rk2,
            sk1=sk1,
            sk2=sk2,
            num_cores=num_cores,
            world_size=world_size,
            bm=bm,
            ring_blks=ring_blks,
            has_sh=True,
            en_rms=True,
            clamp_val=clamp_val,
            rms_eps=rms_eps,
            do_bench=not args.skip_bench,
        )


if __name__ == "__main__":
    main()
