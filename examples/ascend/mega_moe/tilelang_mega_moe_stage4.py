"""Stage 4 Single Persistent Manual-Schedule TileLang Mega-MoE (`1:1` AscendC Parity).

Replaces Z3 auto-schedule with explicit manual-schedule TileLang (`tl.enable_auto_schedule=False`)
combining:
  - 100% TileLang manual-schedule `T.Cube()` persistent AIC pipeline:
      * Full 512 KiB L1 (`3x64K l1a`, `3x64K l1b` shared between Shared/Routed, `4x16K l1_sfa`, `4x16K l1_sfb`)
      * Zero wave barriers (interleaved `take_linear_task` with 1-wave Linear1 lookahead across 2 locality domains)
      * Weight & SF prefetch BEFORE `wait_for_block(kDispatched / kLinear1Ready)`
      * Native Row-Major (`Major::K`) SF DMA (`dn2nz`, ZERO SF transpose!) for Linear1
      * Native `T.gemm_blockscaled` (`MAD_M=256, MAD_K=128, MAD_N=128`) with hardware `unit_flag_ctrl`
      * Direct `L0C -> AIV1 UB` (`sub_blockid=1`) for Linear1 and `L0C -> GM` (`NORMAL_FV`) for Linear2
      * Unified 48-block ring buffer (`routed.l1_acts`, `routed.l2_acts`, `routed.output`)
  - 100% TileLang `T.SimdVF` AIV0 FP4->FP8 NZ weight dequantization + 512-thread SIMT metadata builder +
    early streaming Combine Reduce + RMSNorm interleaved after every K-block.
  - 100% TileLang `T.SimdVF` AIV1 in-place SwiGLU + topk_w + 1x32 MXFP8 Quant (`kWriteThroughShare` mode 12) +
    non-blocking unified event loop (Dispatch Pull, Combine Push, 4-shard hardware MTE3 atomic progress,
    16-block streaming `combine_ready_prefix`, early + final streaming Combine Reduce + RMSNorm).
"""

import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import torch
if os.environ.get("TL_S4_OFFLINE_PRECOMPILE") != "1":
    import torch_npu

_THIS_DIR = Path(__file__).resolve().parent
if len(_THIS_DIR.parents) >= 3:
    _REPO_ROOT = _THIS_DIR.parents[2]
    if (_REPO_ROOT / "tilelang").is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))
if str(_THIS_DIR / "standalone_ops") not in sys.path:
    sys.path.insert(0, str(_THIS_DIR / "standalone_ops"))

import tilelang
import tilelang.ascend.language as T
try:
    from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS
except ModuleNotFoundError:
    COMPILE_FLAGS = [
        "--cce-disable-vf-stack-reserved-ubuf",
        "--cce-disable-asc-reserved-ubuf",
    ]

STAGE4_COMM_PATH = Path(__file__).resolve().parent / "standalone_ops" / "mega_moe_stage4_comm.hpp"
STAGE4_COMM_SRC = STAGE4_COMM_PATH.read_text(encoding="utf-8")
STAGE4_PROF_PATH = Path(__file__).resolve().parent / "standalone_ops" / "mega_moe_stage4_prof.hpp"

PROF_HEADER_BYTES = 128
PROF_DESC_BYTES = 32
PROF_EVENT_BYTES = 16
PROF_NUM_ROLES = 3
PROF_MAX_EVENTS = 4096
PROF_CLOCK_MHZ = 1000

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 256
STORE_BLOCK_M = 128
MX_SF_DIVISOR = 64
K_NUM_COMPLETION_M_BLOCKS = 16
K_NUM_PROGRESS_SHARDS = 4
K_NUM_MAX_RANKS = 256
K_NUM_MAX_EXPERTS = 1024
K_L2_SECTOR_BYTES = 128
K_BUF_ALIGN_BYTES = 512
K_NUM_AI_CORES = 32
K_NUM_FAST_SRC_SLOTS = K_NUM_COMPLETION_M_BLOCKS * BLOCK_M
K_JETTY_CACHE_BYTES_PER_CORE = 3200

TL_URMA_CPP_PATH = Path(__file__).resolve().parent / "standalone_ops" / "tl_urma_channels.cpp"
TL_URMA_SO_PATH = Path(__file__).resolve().parent / "standalone_ops" / "libtl_urma_channels.so"
_URMA_CDLL = None


def ensure_urma_lib() -> ctypes.CDLL:
    """Compile (if needed) into a node-local cache and load the standalone HCOMM URMA helper library.

    Uses a node-local directory (TILELANG_CACHE_DIR or system temp) + content hash + fcntl.flock
    + unique tmp filename so concurrent multi-node Docker ranks sharing an NFS mount never race
    on `os.replace` / `dlopen` (preventing SIGBUS and cross-container PID collisions).
    """
    global _URMA_CDLL, TL_URMA_SO_PATH
    if _URMA_CDLL is not None:
        return _URMA_CDLL
    import fcntl
    import hashlib
    import socket
    import tempfile

    ascend_home = os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/ascend-toolkit/latest"
    if not TL_URMA_CPP_PATH.exists():
        if not TL_URMA_SO_PATH.exists():
            raise FileNotFoundError(f"Neither {TL_URMA_CPP_PATH} nor {TL_URMA_SO_PATH} exists")
        so_path = TL_URMA_SO_PATH
    else:
        cache_dir = Path(os.environ.get("TILELANG_CACHE_DIR") or tempfile.gettempdir()) / "tl_urma_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(TL_URMA_CPP_PATH.read_bytes())
        h.update(f"\0{os.path.realpath(ascend_home)}".encode("utf-8"))
        so_path = cache_dir / f"libtl_urma_channels.{h.hexdigest()[:16]}.so"
        if not so_path.exists():
            lock_path = cache_dir / f"{so_path.name}.lock"
            with open(lock_path, "a+b") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    if not so_path.exists():
                        tmp_so = cache_dir / f"{so_path.name}.tmp.{socket.gethostname()}.{os.getpid()}"
                        cmd = [
                            "g++",
                            "-O2",
                            "-std=c++17",
                            "-shared",
                            "-fPIC",
                            str(TL_URMA_CPP_PATH),
                            f"-I{ascend_home}/include",
                            f"-L{ascend_home}/lib64",
                            "-lascendcl",
                            "-lhccl",
                            "-lhcomm",
                            f"-Wl,-rpath,{ascend_home}/lib64",
                            "-o",
                            str(tmp_so),
                        ]
                        gxx_env = os.environ.copy()
                        gxx_env.pop("CPLUS_INCLUDE_PATH", None)
                        try:
                            subprocess.run(cmd, check=True, env=gxx_env)
                            os.replace(tmp_so, so_path)
                        finally:
                            if tmp_so.exists():
                                tmp_so.unlink(missing_ok=True)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    TL_URMA_SO_PATH = so_path
    lib = ctypes.CDLL(str(so_path))
    lib.tl_urma_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.tl_urma_create.restype = ctypes.c_void_p
    lib.tl_urma_get_device_channels.argtypes = [ctypes.c_void_p]
    lib.tl_urma_get_device_channels.restype = ctypes.c_uint64
    lib.tl_urma_destroy.argtypes = [ctypes.c_void_p]
    lib.tl_urma_destroy.restype = None
    _URMA_CDLL = lib
    return lib


_URMA_GEN_COUNTER = 0
_URMA_ADDR_GEN: dict[int, int] = {}
_WS_INIT_REGISTRY: dict[int, tuple] = {}
_WS_URMA_LAST_GEN: dict[tuple[int, int], int] = {}


class UrmaChannelManager:
    """Manages HCOMM UBC_CTP (URMA) channels for Stage 4 Combine Push on an HCCL SymmBuffer."""

    def __init__(
        self,
        hccl_group_name: str,
        buf_u8: torch.Tensor,
        rank_idx: int,
        num_ranks: int,
        rank_hosts: list[int] | None = None,
        buffer_name: str = "tl_mega_moe_urma_0",
        num_jetties: int = K_NUM_AI_CORES,
    ):
        global _URMA_GEN_COUNTER
        self._lib = ensure_urma_lib()
        self._handle = None
        hosts = list(rank_hosts) if rank_hosts else []
        hosts_arr = (ctypes.c_uint32 * len(hosts))(*hosts) if hosts else None
        stream_ptr = int(torch.npu.current_stream().npu_stream)
        handle = self._lib.tl_urma_create(
            hccl_group_name.encode("utf-8"),
            int(buf_u8.data_ptr()),
            int(buf_u8.nbytes),
            int(rank_idx),
            int(num_ranks),
            int(num_jetties),
            buffer_name.encode("utf-8"),
            hosts_arr,
            len(hosts),
            stream_ptr,
        )
        if not handle:
            raise RuntimeError(f"tl_urma_create failed on rank {rank_idx}")
        self._handle = handle
        self.device_channels_addr = int(self._lib.tl_urma_get_device_channels(handle))
        _URMA_GEN_COUNTER += 1
        self._gen = _URMA_GEN_COUNTER
        _URMA_ADDR_GEN[self.device_channels_addr] = self._gen
        self.urma_rows = torch.empty((num_jetties,), dtype=torch.int32, device=buf_u8.device)

    def destroy(self):
        global _URMA_GEN_COUNTER
        if self._handle is not None:
            self._lib.tl_urma_destroy(self._handle)
            self._handle = None
            _URMA_GEN_COUNTER += 1
            if _URMA_ADDR_GEN.get(self.device_channels_addr) == self._gen:
                _URMA_ADDR_GEN[self.device_channels_addr] = -1

    def __del__(self):
        self.destroy()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _aligned(a: int, b: int) -> int:
    return ((a + b - 1) // b) * b


@dataclass
class Stage4WorkspaceLayout:
    """Exact Python mirror of `tl_mega_s4::Workspace` byte offsets."""

    num_ranks: int
    num_experts: int
    num_shared_experts: int
    num_max_tokens_per_rank: int
    num_topk: int
    hidden: int
    intermediate_hidden: int
    dispatch_urma: bool = False
    enable_inst_prof: bool = False
    num_ai_cores: int = K_NUM_AI_CORES

    def __post_init__(self):
        self.num_ai_cores = int(self.num_ai_cores)
        assert self.num_ai_cores >= 4 and (self.num_ai_cores % 4 == 0), (
            f"num_ai_cores must be a positive multiple of 4 (e.g. 20, 24, 28, 32, 36), got {self.num_ai_cores}"
        )
        assert self.num_experts % self.num_ranks == 0, (
            f"num_experts ({self.num_experts}) must be divisible by num_ranks ({self.num_ranks})"
        )
        assert self.num_experts <= K_NUM_MAX_EXPERTS, (
            f"num_experts ({self.num_experts}) exceeds K_NUM_MAX_EXPERTS ({K_NUM_MAX_EXPERTS})"
        )
        self.shared_intermediate_hidden = self.num_shared_experts * self.intermediate_hidden
        self.num_input_sf_pairs = self.hidden // MX_SF_DIVISOR
        self.num_src_slots_per_expert = _aligned(self.num_max_tokens_per_rank * self.num_topk, K_L2_SECTOR_BYTES // 8)
        self.num_src_indices = self.num_experts * self.num_src_slots_per_expert
        self.fast_slots = _aligned(min(self.num_max_tokens_per_rank, K_NUM_FAST_SRC_SLOTS), K_L2_SECTOR_BYTES // 8)
        self.fast_bank_elems = self.num_experts * self.fast_slots
        self.num_padded_shared_rows = _aligned(self.num_max_tokens_per_rank, BLOCK_M)
        self.num_max_shared_m_blocks = _cdiv(self.num_max_tokens_per_rank, BLOCK_M) if self.num_shared_experts > 0 else 0

        normal_blocks = _cdiv(self.num_ranks * self.num_max_tokens_per_rank * self.num_topk, BLOCK_M)
        ll_tokens = min(self.num_max_tokens_per_rank, K_NUM_FAST_SRC_SLOTS)
        ll_blocks = _cdiv(self.num_ranks * ll_tokens * self.num_topk, BLOCK_M // 2)
        self.num_max_m_blocks = max(normal_blocks, ll_blocks) + self.num_experts // self.num_ranks
        self.num_full_pool_rows = self.num_max_m_blocks * BLOCK_M

        num_compute_blocks = (
            1
            + _cdiv(self.num_ai_cores, self.hidden // BLOCK_N)
            + _cdiv(3 * self.num_ai_cores, self.intermediate_hidden // (BLOCK_N // 2))
        )
        ring_blks = _aligned(num_compute_blocks + 2 * K_NUM_COMPLETION_M_BLOCKS, K_NUM_COMPLETION_M_BLOCKS)
        self.num_ring_blocks = min(self.num_max_m_blocks, ring_blks)
        self.num_ring_rows = self.num_ring_blocks * BLOCK_M
        self.num_max_progress_blocks = self.num_max_shared_m_blocks + self.num_max_m_blocks

        self.src_m_end_ub_stride = _aligned(self.num_ranks, 32 // 4)
        self.src_m_end_gm_stride = _aligned(self.src_m_end_ub_stride, K_L2_SECTOR_BYTES // 4)

        off = 0

        def alloc(num_elems: int, stride_bytes: int, align_bytes: int | None = None) -> int:
            nonlocal off
            al = stride_bytes if align_bytes is None else align_bytes
            start = _aligned(off, al)
            off = start + num_elems * stride_bytes
            return start

        self.off_dispatch_epoch = alloc(1, K_L2_SECTOR_BYTES)
        self.off_retired = alloc(1, K_L2_SECTOR_BYTES)
        self.off_combine_ready_prefix = alloc(K_NUM_MAX_RANKS, K_L2_SECTOR_BYTES)
        self.off_expert_recv_count = alloc(2 * K_NUM_MAX_EXPERTS, 4)
        self.off_expert_recv_stats = alloc(K_NUM_MAX_EXPERTS, 4)
        self.off_fast_src_metadata = alloc(2 * self.fast_bank_elems, 8, K_BUF_ALIGN_BYTES)
        self.off_routed_m_block_count = alloc(1, 4, K_L2_SECTOR_BYTES)
        self.off_urma_jetty_cache = alloc(self.num_ai_cores * K_JETTY_CACHE_BYTES_PER_CORE, 1, K_BUF_ALIGN_BYTES)

        self.off_progress_blocks = alloc(4 * self.num_max_progress_blocks * K_NUM_PROGRESS_SHARDS, K_L2_SECTOR_BYTES)
        self.off_progress_num_issued = alloc(self.num_ai_cores, K_L2_SECTOR_BYTES)
        self.off_progress_metadata_ready = alloc(self.num_ai_cores, K_L2_SECTOR_BYTES)

        self.off_expert_src_m_end = alloc((self.num_experts // self.num_ranks) * self.src_m_end_gm_stride, 4, K_BUF_ALIGN_BYTES)
        self.off_expert_src_m_stride = alloc(self.num_experts // self.num_ranks, 4, K_L2_SECTOR_BYTES)
        self.off_src_token_metadata = alloc(self.num_src_indices, 8, K_BUF_ALIGN_BYTES)
        self.off_expert_token_topk_idx = alloc(self.num_src_indices, 4, K_BUF_ALIGN_BYTES)

        # input
        self.off_input_x = alloc(self.num_max_tokens_per_rank * self.hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_input_x_sf = alloc(self.num_max_tokens_per_rank * _cdiv(self.hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)
        self.off_input_topk_idx = alloc(self.num_max_tokens_per_rank * self.num_topk, 8, K_BUF_ALIGN_BYTES)
        self.off_input_topk_w = alloc(self.num_max_tokens_per_rank * self.num_topk, 4, K_BUF_ALIGN_BYTES)

        # routed
        self.off_routed_l1_x = alloc(self.num_ring_rows * self.hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_routed_l1_sf = alloc(self.num_ring_rows * _cdiv(self.hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)
        self.off_routed_topk_w = alloc(self.num_full_pool_rows, 4, K_BUF_ALIGN_BYTES)
        self.off_routed_src_meta = alloc(self.num_full_pool_rows, 4, K_BUF_ALIGN_BYTES)
        self.off_routed_l2_x = alloc(self.num_ring_rows * self.intermediate_hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_routed_l2_sf = alloc(self.num_ring_rows * _cdiv(self.intermediate_hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)
        self.off_routed_out = alloc(self.num_ring_rows * self.hidden, 2, K_BUF_ALIGN_BYTES)

        # combine_input: 2 alternating banks of (K, max_T, H) BF16; shared_output stays separate
        self.combine_bank_elems = self.num_topk * self.num_max_tokens_per_rank * self.hidden
        self.combine_elems = 2 * self.combine_bank_elems
        self.off_combine_input = alloc(self.combine_elems, 2, K_BUF_ALIGN_BYTES)
        self.shared_out_elems = (self.num_max_tokens_per_rank * self.hidden) if self.num_shared_experts > 0 else 0
        self.off_shared_output = alloc(self.shared_out_elems, 2, K_BUF_ALIGN_BYTES)

        # shared_l2_acts
        sh_rows = self.num_padded_shared_rows if self.num_shared_experts > 0 else 0
        self.off_shared_l2_x = alloc(sh_rows * self.shared_intermediate_hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_shared_l2_sf = alloc(sh_rows * _cdiv(self.shared_intermediate_hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)

        self.off_token_dst_meta = alloc(self.num_max_tokens_per_rank * self.num_topk, 4, K_BUF_ALIGN_BYTES)
        self.dispatch_num_banks = 3
        self.dispatch_sentinel_chunk_bytes = 512
        self.dispatch_row_bytes = _aligned(self.hidden + self.num_input_sf_pairs * 2 + 32, self.dispatch_sentinel_chunk_bytes)
        if self.dispatch_urma:
            self.dispatch_send_bytes = self.num_max_tokens_per_rank * self.dispatch_row_bytes
            self.dispatch_recv_bytes = (
                self.dispatch_num_banks * self.num_ranks * self.num_max_tokens_per_rank * self.dispatch_row_bytes
            )
            self.off_dispatch_urma_send = alloc(self.dispatch_send_bytes, 1, K_BUF_ALIGN_BYTES)
            self.off_dispatch_urma_recv = alloc(self.dispatch_recv_bytes, 1, K_BUF_ALIGN_BYTES)
        else:
            self.dispatch_send_bytes = 0
            self.dispatch_recv_bytes = 0
            self.off_dispatch_urma_send = 0
            self.off_dispatch_urma_recv = 0
        self.num_aligned_bytes = _aligned(off, 2 * 1024 * 1024)
        self.trace_bytes = _aligned(self.num_ai_cores * 16 * 8, K_BUF_ALIGN_BYTES)
        self.prof_num_roles = PROF_NUM_ROLES
        self.prof_num_blocks = self.num_ai_cores
        self.prof_max_events = PROF_MAX_EVENTS
        self.prof_event_bytes = PROF_EVENT_BYTES
        self.prof_bytes = (
            PROF_HEADER_BYTES
            + PROF_NUM_ROLES * self.num_ai_cores * PROF_DESC_BYTES
            + PROF_NUM_ROLES * self.num_ai_cores * PROF_MAX_EVENTS * PROF_EVENT_BYTES
        )
        self.off_prof = self.num_aligned_bytes if self.enable_inst_prof else 0
        self.ws_total_bytes = (
            _aligned(self.off_prof + self.prof_bytes, 2 * 1024 * 1024)
            if self.enable_inst_prof
            else self.num_aligned_bytes
        )

    def prof_view(self, buf_u8: torch.Tensor) -> torch.Tensor:
        """Return zero-copy uint8 view of the appended device-side cycle profile buffer."""
        assert self.enable_inst_prof, "Stage4WorkspaceLayout must be created with enable_inst_prof=True"
        assert buf_u8.dtype == torch.uint8 and buf_u8.numel() >= self.off_prof + self.prof_bytes
        return buf_u8[self.off_prof : self.off_prof + self.prof_bytes]

    def save_profile(self, buf_u8: torch.Tensor, path: str | Path) -> Path:
        """Copy the device-side profile buffer to host and write raw binary dump."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(self.prof_view(buf_u8).detach().cpu().contiguous().numpy().tobytes())
        return out_path

    def layout_signature(self, use_sentinel: bool) -> tuple:
        """Unique layout fingerprint to prevent mismatched kernels from sharing an un-reinitialized ws_u8."""
        return (
            self.num_ranks,
            self.num_experts,
            self.num_shared_experts,
            self.num_max_tokens_per_rank,
            self.num_topk,
            self.hidden,
            self.intermediate_hidden,
            self.dispatch_urma,
            self.enable_inst_prof,
            self.num_ai_cores,
            bool(use_sentinel),
            self.off_combine_input,
            self.off_dispatch_urma_recv,
        )

    def init_workspace(self, buf_u8: torch.Tensor, use_sentinel: bool = True) -> None:
        """Zero control/scratch state and initialize combine/dispatch sentinel banks when enabled."""
        buf_u8.zero_()
        if use_sentinel:
            comb_bytes = self.combine_elems * 2
            # BUG-15c: Initialize combine sentinel banks to BF16 -sNaN (0xFF81 == int16(-127))
            # instead of 0xFFFF (-qNaN) so IEEE BF16 -qNaN never collides with the sentinel.
            buf_u8[self.off_combine_input : self.off_combine_input + comb_bytes].view(torch.int16).fill_(-127)
            if self.dispatch_urma and self.dispatch_recv_bytes > 0:
                # R-01: Initialize dispatch sentinel banks to alternating FP8 +NaN/-NaN (0xFF7F == int16(-129),
                # repeating to 0xFF7FFF7FFF7FFF7F) so uniform FP8 -NaN (0xFF) never stalls arrival polling.
                buf_u8[self.off_dispatch_urma_recv : self.off_dispatch_urma_recv + self.dispatch_recv_bytes].view(
                    torch.int16
                ).fill_(-129)
        ws_ptr = int(buf_u8.data_ptr())
        _WS_INIT_REGISTRY[ws_ptr] = self.layout_signature(use_sentinel)
        # Clear any stale URMA cache-generation entries tied to this workspace buffer.
        for k in [k for k in _WS_URMA_LAST_GEN if k[0] == ws_ptr]:
            _WS_URMA_LAST_GEN.pop(k, None)

    def slice_views(self, buf_u8: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return zero-copy PyTorch views into the single symmetric workspace buffer."""
        assert buf_u8.dtype == torch.uint8 and buf_u8.numel() >= self.num_aligned_bytes

        def view(offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            nbytes = elem_bytes
            for d in shape:
                nbytes *= d
            return buf_u8[offset : offset + nbytes].view(dtype).view(*shape)

        sf_h = self.hidden // MX_SF_DIVISOR
        sf_i = self.intermediate_hidden // MX_SF_DIVISOR
        sf_si = self.shared_intermediate_hidden // MX_SF_DIVISOR if self.num_shared_experts > 0 else 1
        comb_in = view(self.off_combine_input, (2, self.num_topk, self.num_max_tokens_per_rank, self.hidden), torch.bfloat16)
        sh_out = (
            view(self.off_shared_output, (self.num_max_tokens_per_rank, self.hidden), torch.bfloat16)
            if self.num_shared_experts > 0
            else comb_in[0, 0]
        )
        return {
            "buf_u8": buf_u8,
            "in_x": view(self.off_input_x, (self.num_max_tokens_per_rank, self.hidden), torch.float8_e4m3fn),
            "in_x_sf": view(self.off_input_x_sf, (self.num_max_tokens_per_rank, sf_h), torch.uint16),
            "topk_idx": view(self.off_input_topk_idx, (self.num_max_tokens_per_rank, self.num_topk), torch.int64),
            "topk_weights": view(self.off_input_topk_w, (self.num_max_tokens_per_rank, self.num_topk), torch.float32),
            "r_l1_x": view(self.off_routed_l1_x, (self.num_ring_rows, self.hidden), torch.float8_e4m3fn),
            "r_l1_sf": view(self.off_routed_l1_sf, (self.num_ring_rows, sf_h), torch.uint16),
            "r_l2_x": view(self.off_routed_l2_x, (self.num_ring_rows, self.intermediate_hidden), torch.float8_e4m3fn),
            "r_l2_sf": view(self.off_routed_l2_sf, (self.num_ring_blocks, sf_i, BLOCK_M), torch.uint16),
            "r_out": view(self.off_routed_out, (self.num_ring_rows, self.hidden), torch.bfloat16),
            "sh_l2_x": view(
                self.off_shared_l2_x,
                (max(self.num_padded_shared_rows, BLOCK_M), max(self.shared_intermediate_hidden, 128)),
                torch.float8_e4m3fn,
            )
            if self.num_shared_experts > 0
            else view(self.off_routed_l2_x, (BLOCK_M, self.intermediate_hidden), torch.float8_e4m3fn),
            "sh_l2_sf": view(
                self.off_shared_l2_sf,
                (max(self.num_max_shared_m_blocks, 1), sf_si, BLOCK_M),
                torch.uint16,
            )
            if self.num_shared_experts > 0
            else view(self.off_routed_l2_sf, (1, sf_i, BLOCK_M), torch.uint16),
            "comb_in": comb_in,
            "sh_out": sh_out,
            "expert_recv_stats": view(
                self.off_expert_recv_stats, (self.num_ranks, self.num_experts // self.num_ranks), torch.int32
            ),
        }


def _interleave_w(t: torch.Tensor) -> torch.Tensor:
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_w(t: torch.Tensor) -> torch.Tensor:
    *batch, n, k = t.shape
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 else 32
    blocks = t.view(torch.uint8).reshape(*shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _scale_fp4_sf(sf: torch.Tensor) -> torch.Tensor:
    exp = sf.view(torch.uint8)
    exp = torch.where(exp == 255, exp, exp + 6)
    return exp.contiguous().view(torch.uint16)


def transform_weights_stage4(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
):
    """Pure-PyTorch 1:1 equivalent of `deep_gemm.transform_weights_for_mega_moe`."""
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    l1_w_t = _to_nz(_interleave_w(l1_w))
    l1_sf_t = _interleave_w(l1_sf).transpose(-1, -2).contiguous()
    l2_w_t = _to_nz(_reshape_w(l2_w))
    l2_sf_t = _reshape_w(l2_sf).transpose(-1, -2).contiguous()
    if l1_w.dtype == torch.int8:
        l1_sf_t = _scale_fp4_sf(l1_sf_t)
        l2_sf_t = _scale_fp4_sf(l2_sf_t)
    else:
        l1_sf_t = l1_sf_t.view(torch.uint16)
        l2_sf_t = l2_sf_t.view(torch.uint16)
    return (l1_w_t, l1_sf_t), (l2_w_t, l2_sf_t)


# ===========================================================================
# TileLang Vector SIMD Compute Macros (AIV0 Dequant + AIV1 In-Place SwiGLU+Quant)
# ===========================================================================


@T.macro
def tl_s4_dequant_fp4_to_fp8_ub(ub_fp4_i8, slot_idx, ub_nz, nz_idx, num_nz_stages: int, num_bytes: int):
    """Expand packed FP4 to 1/64-scaled FP8 NZ."""
    with T.SimdVF():
        mask_b8 = T.simd.pset(8)
        shift_left = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
        shift_right = T.simd.vdup(T.int8(2), "int8")
        fp8_mask = T.simd.vdup(T.int8(-100), "int8")  # 0x9c

        dst_flat = T.view(ub_nz, (num_nz_stages, num_bytes * 2), dtype="int8")

        src_ptr = T.simd.make_ubuf_ptr(T.access_ptr(ub_fp4_i8[slot_idx, 0], "r", extent=num_bytes), "int8")
        for blk in T.serial(num_bytes // 1024):
            for vec in T.unroll(8):
                # Load 128 packed bytes and duplicate each into the two nibble lanes.
                packed, src_ptr = T.simd.vld(src_ptr, dist="US_B8", post_inc=128)
                shifted = T.simd.vshr(T.simd.vshl(packed, shift_left, mask_b8), shift_right, mask_b8)
                fp8 = T.simd.vand(shifted, fp8_mask, mask_b8)
                T.simd.vsts(dst_flat[nz_idx, blk * 2048 + vec * 256], fp8, mask_b8, dist="NORM_B8")


@T.macro
def _quant_store_pair(
    v_vec,
    row,
    pair_idx: int,
    stage_idx,
    out_bytes,
    ub_sf_i16,
    mask_f32,
    mask32_f32,
    mask_hi32_f32,
    mask16,
    exp_mask,
    sub8_exp,
    inv_bias,
    hi_idx_u32,
    sglang_quant: bool = False,
):
    """Quantize 64 FP32 lanes (2x32 MXFP8 blocks) and store packed FP8 + UE8M0 scale pair."""
    if sglang_quant:
        v_vec = T.simd.vcvt(T.simd.vcvt(v_vec, "bfloat16", mask_f32), "float32", mask16)
    abs_v = T.reinterpret(T.simd.vabs(v_vec, mask_f32), "uint32x64")
    hi_max = T.simd.vdupv(T.simd.vcmax(abs_v, mask_hi32_f32))
    lo_max = T.simd.vdupv(T.simd.vcmax(abs_v, mask32_f32))
    sel_max = T.simd.vsel(lo_max, hi_max, mask32_f32)
    sel_min = T.simd.vmaxs(sel_max, T.uint32(0x38D1B717), mask_f32)
    sel_adj = sel_min if sglang_quant else T.simd.vadds(sel_min, T.uint32(0x001FFFFF), mask_f32)
    exp_bits = T.simd.vmins(
        T.simd.vsub(T.simd.vand(sel_adj, exp_mask, mask_f32), sub8_exp, mask_f32),
        T.uint32(0x7F000000),
        mask_f32,
    )
    inv_scale = T.reinterpret(T.simd.vsub(inv_bias, exp_bits, mask_f32), "float32x64")
    scaled = T.simd.vmul(v_vec, inv_scale, mask_f32)
    if sglang_quant:
        scaled = T.simd.vmaxs(T.simd.vmins(scaled, T.float32(448.0), mask_f32), T.float32(-448.0), mask_f32)
    fp8_vec = T.simd.vcvt(scaled, "float8_e4m3fn", mask_f32)
    T.simd.vsts(out_bytes[stage_idx, row, pair_idx * 64], fp8_vec, mask_f32, "PK4_B32")
    e_sh = T.simd.vshrs(exp_bits, 23, mask_f32)
    e_hi = T.simd.vselr(e_sh, hi_idx_u32)
    sf_pk, _unused = T.simd.vintlv(T.reinterpret(e_sh, "uint8x256"), T.reinterpret(e_hi, "uint8x256"))
    T.simd.vsts(ub_sf_i16[256 + stage_idx * 256 + pair_idx * 128 + row], T.reinterpret(sf_pk, "int16x128"), mask16, "ONEPT_B16")


@T.macro
def tl_s4_swiglu_quant_inplace_ub(
    ub_accum,
    stage_idx,
    ub_rw_f32,
    ub_sf_i16,
    valid_m,
    clamp_val,
    apply_weight: bool,
    soft_clamp: bool = False,
    sglang_quant: bool = False,
):
    """In-place SwiGLU + optional soft_clamp (GLM-CSA) + optional route_weight + 1x32 MXFP8 Quant (with optional SGLang mode).

    1:1 AscendC vf_swiglu_quant parity: 2-row (4-vector) unrolled loop hiding vexpdif/vdiv latency,
    PK4_B32 direct FP8 quarter-pack store, and vselr+vintlv+ONEPT_B16 direct UE8M0 scale store.
    Compile-time specialized on `soft_clamp` and `sglang_quant` for zero overhead when disabled.
    """
    with T.SimdVF():
        out_bytes = T.view(ub_accum, (2, 512, 128), dtype="uint8")
        mask_f32 = T.simd.pset(32)
        mask32_f32 = T.simd.pset(32, "PAT_VL32")
        mask_hi32_f32 = T.simd.pnot(mask32_f32, mask_f32)
        mask16 = T.simd.pset(16)

        zero_bf16 = T.simd.vdup(T.bfloat16(0), "bfloat16")
        zero_f32 = T.reinterpret(zero_bf16, "float32x64")
        exp_mask = T.simd.vdup(T.uint32(0x7F800000), "uint32")
        sub8_exp = T.simd.vdup(T.uint32(0x04000000), "uint32")
        inv_bias = T.simd.vdup(T.uint32(0x7F000000), "uint32")
        hi_idx_u32 = T.simd.vadds(T.reinterpret(T.simd.vci(0, "int32"), "uint32x64"), T.uint32(32), mask32_f32)
        if soft_clamp:
            sf_two_over_L = T.float32(2.0) / clamp_val
            sf_neg_two_L = T.simd.vdup(T.float32(-2.0) * clamp_val, "float32")

        gate_ptr = T.simd.make_ubuf_ptr(T.access_ptr(ub_accum[stage_idx, 0, 0], "r", extent=32768), "bfloat16")
        up_ptr = T.simd.make_ubuf_ptr(T.access_ptr(ub_accum[stage_idx, 0, 128], "r", extent=32640), "bfloat16")
        if apply_weight:
            rw_ptr = T.simd.make_ubuf_ptr(T.access_ptr(ub_rw_f32[0], "r", extent=128), "float32")

        for m2 in T.serial((valid_m + 1) // 2):
            r0 = m2 * 2
            r1 = r0 + 1

            # Load 2 rows of gate/up as 4 FP32 vectors (odd valid_m safely uses padding row < 128)
            g_bf16_0, gate_ptr = T.simd.vld(gate_ptr, post_inc=256)
            u_bf16_0, up_ptr = T.simd.vld(up_ptr, post_inc=256)
            g_bf16_1, gate_ptr = T.simd.vld(gate_ptr, post_inc=256)
            u_bf16_1, up_ptr = T.simd.vld(up_ptr, post_inc=256)
            g0_raw, g1_raw = T.simd.vintlv(zero_bf16, g_bf16_0)
            u0_raw, u1_raw = T.simd.vintlv(zero_bf16, u_bf16_0)
            g2_raw, g3_raw = T.simd.vintlv(zero_bf16, g_bf16_1)
            u2_raw, u3_raw = T.simd.vintlv(zero_bf16, u_bf16_1)

            if soft_clamp:
                # GLM-CSA soft clamp: L * tanh(x / L) = L + (-2L) / (exp(min(2x/L, 80)) + 1)
                # 4-way pipelined bare HW SFU vexp/vdiv (precision="ftz_true") + algebraic fold (zero RAW stalls)
                tz_g0 = T.simd.vmuls(T.reinterpret(g0_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_g1 = T.simd.vmuls(T.reinterpret(g1_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_u0 = T.simd.vmuls(T.reinterpret(u0_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_u1 = T.simd.vmuls(T.reinterpret(u1_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_g0 = T.simd.vmins(tz_g0, T.float32(80.0), mask_f32)
                tz_g1 = T.simd.vmins(tz_g1, T.float32(80.0), mask_f32)
                tz_u0 = T.simd.vmins(tz_u0, T.float32(80.0), mask_f32)
                tz_u1 = T.simd.vmins(tz_u1, T.float32(80.0), mask_f32)
                ex_g0 = T.simd.vexp(tz_g0, mask_f32, precision="ftz_true")
                ex_g1 = T.simd.vexp(tz_g1, mask_f32, precision="ftz_true")
                ex_u0 = T.simd.vexp(tz_u0, mask_f32, precision="ftz_true")
                ex_u1 = T.simd.vexp(tz_u1, mask_f32, precision="ftz_true")
                ez_g0 = T.simd.vadds(ex_g0, T.float32(1.0), mask_f32)
                ez_g1 = T.simd.vadds(ex_g1, T.float32(1.0), mask_f32)
                ez_u0 = T.simd.vadds(ex_u0, T.float32(1.0), mask_f32)
                ez_u1 = T.simd.vadds(ex_u1, T.float32(1.0), mask_f32)
                d_g0 = T.simd.vdiv(sf_neg_two_L, ez_g0, mask_f32, precision="ftz_true")
                d_g1 = T.simd.vdiv(sf_neg_two_L, ez_g1, mask_f32, precision="ftz_true")
                d_u0 = T.simd.vdiv(sf_neg_two_L, ez_u0, mask_f32, precision="ftz_true")
                d_u1 = T.simd.vdiv(sf_neg_two_L, ez_u1, mask_f32, precision="ftz_true")
                g0 = T.simd.vadds(d_g0, clamp_val, mask_f32)
                g1 = T.simd.vadds(d_g1, clamp_val, mask_f32)
                u0 = T.simd.vadds(d_u0, clamp_val, mask_f32)
                u1 = T.simd.vadds(d_u1, clamp_val, mask_f32)
                e0 = T.simd.vexpdif(zero_f32, g0, mask_f32)
                e1 = T.simd.vexpdif(zero_f32, g1, mask_f32)

                tz_g2 = T.simd.vmuls(T.reinterpret(g2_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_g3 = T.simd.vmuls(T.reinterpret(g3_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_u2 = T.simd.vmuls(T.reinterpret(u2_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_u3 = T.simd.vmuls(T.reinterpret(u3_raw, "float32x64"), sf_two_over_L, mask_f32)
                tz_g2 = T.simd.vmins(tz_g2, T.float32(80.0), mask_f32)
                tz_g3 = T.simd.vmins(tz_g3, T.float32(80.0), mask_f32)
                tz_u2 = T.simd.vmins(tz_u2, T.float32(80.0), mask_f32)
                tz_u3 = T.simd.vmins(tz_u3, T.float32(80.0), mask_f32)
                ex_g2 = T.simd.vexp(tz_g2, mask_f32, precision="ftz_true")
                ex_g3 = T.simd.vexp(tz_g3, mask_f32, precision="ftz_true")
                ex_u2 = T.simd.vexp(tz_u2, mask_f32, precision="ftz_true")
                ex_u3 = T.simd.vexp(tz_u3, mask_f32, precision="ftz_true")
                ez_g2 = T.simd.vadds(ex_g2, T.float32(1.0), mask_f32)
                ez_g3 = T.simd.vadds(ex_g3, T.float32(1.0), mask_f32)
                ez_u2 = T.simd.vadds(ex_u2, T.float32(1.0), mask_f32)
                ez_u3 = T.simd.vadds(ex_u3, T.float32(1.0), mask_f32)
                d_g2 = T.simd.vdiv(sf_neg_two_L, ez_g2, mask_f32, precision="ftz_true")
                d_g3 = T.simd.vdiv(sf_neg_two_L, ez_g3, mask_f32, precision="ftz_true")
                d_u2 = T.simd.vdiv(sf_neg_two_L, ez_u2, mask_f32, precision="ftz_true")
                d_u3 = T.simd.vdiv(sf_neg_two_L, ez_u3, mask_f32, precision="ftz_true")
                g2 = T.simd.vadds(d_g2, clamp_val, mask_f32)
                g3 = T.simd.vadds(d_g3, clamp_val, mask_f32)
                u2 = T.simd.vadds(d_u2, clamp_val, mask_f32)
                u3 = T.simd.vadds(d_u3, clamp_val, mask_f32)
                e2 = T.simd.vexpdif(zero_f32, g2, mask_f32)
                e3 = T.simd.vexpdif(zero_f32, g3, mask_f32)
            else:
                # R-03: Clamp gate to [-80.0, clamp_val] so exp(-g) never overflows FP32 (+Inf) or produces
                # -Inf/+Inf -> NaN contaminating the 1x32 MXFP8 block scale (SiLU(-80) == -1.4e-33 ~ 0).
                g0 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(g0_raw, "float32x64"), clamp_val, mask_f32), T.float32(-80.0), mask_f32)
                u0 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u0_raw, "float32x64"), clamp_val, mask_f32), -clamp_val, mask_f32)
                e0 = T.simd.vexpdif(zero_f32, g0, mask_f32)

                g1 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(g1_raw, "float32x64"), clamp_val, mask_f32), T.float32(-80.0), mask_f32)
                u1 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u1_raw, "float32x64"), clamp_val, mask_f32), -clamp_val, mask_f32)
                e1 = T.simd.vexpdif(zero_f32, g1, mask_f32)

                g2 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(g2_raw, "float32x64"), clamp_val, mask_f32), T.float32(-80.0), mask_f32)
                u2 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u2_raw, "float32x64"), clamp_val, mask_f32), -clamp_val, mask_f32)
                e2 = T.simd.vexpdif(zero_f32, g2, mask_f32)

                g3 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(g3_raw, "float32x64"), clamp_val, mask_f32), T.float32(-80.0), mask_f32)
                u3 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u3_raw, "float32x64"), clamp_val, mask_f32), -clamp_val, mask_f32)
                e3 = T.simd.vexpdif(zero_f32, g3, mask_f32)

            # SwiGLU + optional route_weight across all 4 vectors (4-way pipelined bare HW asc_div hiding SFU latency)
            e0 = T.simd.vadds(e0, T.float32(1.0), mask_f32)
            e1 = T.simd.vadds(e1, T.float32(1.0), mask_f32)
            e2 = T.simd.vadds(e2, T.float32(1.0), mask_f32)
            e3 = T.simd.vadds(e3, T.float32(1.0), mask_f32)
            q0 = T.simd.vdiv(g0, e0, mask_f32, precision="ftz_true")
            q1 = T.simd.vdiv(g1, e1, mask_f32, precision="ftz_true")
            q2 = T.simd.vdiv(g2, e2, mask_f32, precision="ftz_true")
            q3 = T.simd.vdiv(g3, e3, mask_f32, precision="ftz_true")
            v0 = T.simd.vmul(q0, u0, mask_f32)
            v1 = T.simd.vmul(q1, u1, mask_f32)
            v2 = T.simd.vmul(q2, u2, mask_f32)
            v3 = T.simd.vmul(q3, u3, mask_f32)
            if apply_weight:
                w0, rw_ptr = T.simd.vld(rw_ptr, "BRC_B32", post_inc=1)
                w1, rw_ptr = T.simd.vld(rw_ptr, "BRC_B32", post_inc=1)
                v0 = T.simd.vmul(v0, w0, mask_f32)
                v1 = T.simd.vmul(v1, w0, mask_f32)
                v2 = T.simd.vmul(v2, w1, mask_f32)
                v3 = T.simd.vmul(v3, w1, mask_f32)

            _quant_store_pair(v0, r0, 0, stage_idx, out_bytes, ub_sf_i16, mask_f32, mask32_f32, mask_hi32_f32, mask16, exp_mask, sub8_exp, inv_bias, hi_idx_u32, sglang_quant)
            _quant_store_pair(v1, r0, 1, stage_idx, out_bytes, ub_sf_i16, mask_f32, mask32_f32, mask_hi32_f32, mask16, exp_mask, sub8_exp, inv_bias, hi_idx_u32, sglang_quant)
            _quant_store_pair(v2, r1, 0, stage_idx, out_bytes, ub_sf_i16, mask_f32, mask32_f32, mask_hi32_f32, mask16, exp_mask, sub8_exp, inv_bias, hi_idx_u32, sglang_quant)
            _quant_store_pair(v3, r1, 1, stage_idx, out_bytes, ub_sf_i16, mask_f32, mask32_f32, mask_hi32_f32, mask16, exp_mask, sub8_exp, inv_bias, hi_idx_u32, sglang_quant)


# ===========================================================================
# Stage 4 Manual-Schedule Persistent TileLang Megakernel Builder
# ===========================================================================


def build_mega_moe_stage4(
    num_ranks: int,
    num_experts: int,
    num_shared_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    has_rms_norm: bool = True,
    low_latency: bool = False,
    soft_clamp: bool = False,
    shared_routed_post_scale: float | None = None,
    combine_urma: bool = False,
    dispatch_urma: bool = False,
    dispatch_urma_experts: int = 0,
    use_sentinel_combine: bool | None = None,
    opt_meta: bool = True,
    opt_disp: bool = True,
    opt_aiv0_prereduce: bool = True,
    opt_tail_comb: bool = False,
    opt_reduce_steal: bool = False,
    opt_hybrid_sharded_reduce: bool = False,
    opt_b3_head_coop: bool = True,
    opt_scalar_disp_pub: bool | None = None,
    opt_coop_disp_aiv0: int | None = None,
    opt_coop_disp_blks: int = 0,
    opt_coop_disp_min_tokens: int = -1,
    opt_coop_disp_max_tokens: int = -1,
    early_shared_l2: bool = False,
    rms_sentinel_half_db: bool = True,
    trace_offset_bytes: int = 0,
    sim_meta_delay_cycles: int = 0,
    sim_pull_delay_cycles: int = 0,
    sim_push_delay_cycles: int = 0,
    sim_tail_delay_cycles: int = 0,
    enable_inst_prof: bool = False,
    prof_sync_mode: int = 0,
    prof_k_sample_tasks: int = 2,
    num_ai_cores: int = K_NUM_AI_CORES,
):
    """Compile the Stage 4 1:1 AscendC-Parity TileLang Mega-MoE kernel (1 launch / rank, Prefill & Decode).

    Optional GLM-CSA / SGLang / EP64 modes (compile-time specialized, zero overhead when disabled):
      - `soft_clamp=True`: applies smooth `L * tanh(x / L)` to gate and up (requires finite positive
        `activation_clamp` at launch time; passing `+inf` or `<= 0` produces NaN/invalid clamp).
      - `shared_routed_post_scale`: finite float enabling SGLang semantics (defers route weights to
        Combine, accumulates routed sum * scale + shared output in FP32 with a single final BF16
        round, and uses accurate `+0x001FFFFF` UE8M0 round-up MXFP8 quant without `+/-448` clipping).
        Requires `num_shared_experts > 0` and `has_rms_norm=False`.
      - `combine_urma=True`: enables 2-lane HCOMM UBC_CTP (URMA) Combine Push with dual-bank
        `0xFF81` (BF16 `-sNaN`) Sentinel protocol (`use_sentinel_combine=True`) for EP8/16/32/64 low-latency Decode.
      - `dispatch_urma=True, dispatch_urma_experts=2` (E2): enables Selective Dispatch URMA Write for
        the first 2 local experts (`E<2`) before metadata completes, eliminating first-wave inter-node pull stalls.
      - `opt_b3_head_coop=True` (B3, default ON in `low_latency=True`): enables Scalar `kDispatched`
        publication (`TL_S4_OPT_SCALAR_DISP_PUB=1`, active for all `T`) + runtime-gated 48-AIV
        (`16 AIV0 + 32 AIV1`) cooperative first-wave dispatch (`TL_S4_OPT_COOP_DISP_AIV0=16`),
        automatically activated when `32 < T * K / E_local <= 96` (i.e. `37 <= T <= 108` on GLM EP64)
        and transparently bypassing to `32:32` for small `T <= 36` and compute-heavy `T > 108` without
        recompilation. Set `opt_b3_head_coop=False` to disable B3 completely (clean 32:32 E2 baseline).
        Override bounds via `opt_coop_disp_min_tokens` / `opt_coop_disp_max_tokens` (`-1`=auto, `0`=unbounded).
    """
    num_ai_cores = int(num_ai_cores)
    assert num_ai_cores >= 4 and (num_ai_cores % 4 == 0), (
        f"num_ai_cores must be a positive multiple of 4 (e.g. 20, 24, 28, 32, 36), got {num_ai_cores}"
    )
    assert num_experts % num_ranks == 0, (
        f"num_experts ({num_experts}) must be divisible by num_ranks ({num_ranks})"
    )
    assert num_experts <= K_NUM_MAX_EXPERTS, (
        f"num_experts ({num_experts}) exceeds K_NUM_MAX_EXPERTS ({K_NUM_MAX_EXPERTS})"
    )
    e_local_cfg = num_experts // num_ranks
    eff_scalar_disp_pub = (
        (bool(opt_b3_head_coop) and bool(low_latency))
        if opt_scalar_disp_pub is None
        else bool(opt_scalar_disp_pub)
    )
    default_coop_aiv0 = min(num_ai_cores // 2, max(0, num_ai_cores - e_local_cfg))
    eff_coop_disp_aiv0 = (
        (default_coop_aiv0 if (opt_b3_head_coop and low_latency) else 0)
        if opt_coop_disp_aiv0 is None
        else int(opt_coop_disp_aiv0)
    )
    assert 0 <= eff_coop_disp_aiv0 <= num_ai_cores, (
        f"opt_coop_disp_aiv0 ({eff_coop_disp_aiv0}) must be in [0, num_ai_cores={num_ai_cores}]"
    )
    if combine_urma:
        assert low_latency and num_ranks in (8, 16, 32, 64), (
            f"combine_urma=True requires low_latency=True and num_ranks in (8,16,32,64), got low_latency={low_latency}, num_ranks={num_ranks}"
        )
    use_sentinel = bool(combine_urma or (low_latency and num_ranks > 8)) if use_sentinel_combine is None else bool(use_sentinel_combine)
    if combine_urma:
        assert use_sentinel, "combine_urma=True requires use_sentinel_combine=True"
    if dispatch_urma:
        assert combine_urma and num_ranks <= 64, "dispatch_urma=True requires combine_urma=True and num_ranks <= 64"
    if dispatch_urma_experts != 0:
        assert dispatch_urma, "dispatch_urma_experts > 0 requires dispatch_urma=True"
        assert 0 < int(dispatch_urma_experts) <= (num_experts // num_ranks), (
            f"dispatch_urma_experts must be in [0, E_local={num_experts // num_ranks}], got {dispatch_urma_experts}"
        )
    if low_latency:
        assert num_max_tokens_per_rank <= K_NUM_FAST_SRC_SLOTS, (
            f"low_latency=True requires num_max_tokens_per_rank <= {K_NUM_FAST_SRC_SLOTS}, got {num_max_tokens_per_rank}"
        )
    sglang_shared = shared_routed_post_scale is not None
    if sglang_shared:
        assert num_shared_experts > 0 and math.isfinite(shared_routed_post_scale) and (not has_rms_norm), (
            "shared_routed_post_scale requires num_shared_experts > 0, finite scale, and has_rms_norm=False"
        )
        sglang_scale_bits = struct.unpack("<I", struct.pack("<f", float(shared_routed_post_scale)))[0]
    else:
        sglang_scale_bits = 0x3F800000
    if enable_inst_prof:
        assert not trace_offset_bytes, "enable_inst_prof=True cannot be combined with trace_offset_bytes"
        assert STAGE4_PROF_PATH.exists(), f"Missing profiler header: {STAGE4_PROF_PATH}"
    ws_layout = Stage4WorkspaceLayout(
        num_ranks=num_ranks,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
        dispatch_urma=dispatch_urma,
        enable_inst_prof=enable_inst_prof,
        num_ai_cores=num_ai_cores,
    )

    E_local = num_experts // num_ranks
    SI = num_shared_experts * intermediate_hidden if num_shared_experts > 0 else intermediate_hidden
    SF_H = hidden // MX_SF_DIVISOR
    SF_I = intermediate_hidden // MX_SF_DIVISOR
    SF_SI = SI // MX_SF_DIVISOR
    SF_CHUNK = 32
    MAD_M, MAD_N, MAD_K = 256, 128, 128
    NUM_FP4_STAGES = 4
    FP4_STAGE_BYTES = BLOCK_N * BLOCK_K // 2
    V_SCRATCH_BYTES = BLOCK_N * BLOCK_K

    N1_BLKS = intermediate_hidden // (BLOCK_N // 2)
    N2_BLKS = hidden // BLOCK_N
    SH_N1_BLKS = SI // (BLOCK_N // 2)
    RING_BLKS = ws_layout.num_ring_blocks
    RING_ROWS = ws_layout.num_ring_rows
    SH_M_BLKS = max(ws_layout.num_max_shared_m_blocks, 1)
    PADDED_SH_ROWS = max(ws_layout.num_padded_shared_rows, BLOCK_M)
    WS_BYTES = (
        max(ws_layout.ws_total_bytes, int(trace_offset_bytes) + ws_layout.trace_bytes)
        if trace_offset_bytes
        else ws_layout.ws_total_bytes
    )

    prof_header = (
        f"#define TL_S4_PROF_ENABLE 1\n"
        f"#define TL_S4_PROF_OFFSET {ws_layout.off_prof}ull\n"
        f"#define TL_S4_PROF_NUM_BLOCKS {num_ai_cores}\n"
        f"#define TL_S4_PROF_MAX_EVENTS {PROF_MAX_EVENTS}\n"
        f"#define TL_S4_PROF_CLOCK_MHZ {PROF_CLOCK_MHZ}\n"
        f"#define TL_S4_PROF_SYNC_MODE {1 if prof_sync_mode else 0}\n"
        + STAGE4_PROF_PATH.read_text(encoding="utf-8")
        + "\n"
        if enable_inst_prof
        else "#define TL_S4_PROF_ENABLE 0\n"
    )
    header_src = (
        f"#define TL_S4_NUM_AI_CORES {num_ai_cores}\n"
        f"#define TL_S4_NUM_RANKS {num_ranks}\n"
        f"#define TL_S4_NUM_EXPERTS {num_experts}\n"
        f"#define TL_S4_NUM_SHARED_EXPERTS {num_shared_experts}\n"
        f"#define TL_S4_NUM_MAX_TOKENS {num_max_tokens_per_rank}\n"
        f"#define TL_S4_NUM_TOPK {num_topk}\n"
        f"#define TL_S4_HIDDEN {hidden}\n"
        f"#define TL_S4_INTERMEDIATE {intermediate_hidden}\n"
        f"#define TL_S4_HAS_RMS_NORM {1 if has_rms_norm else 0}\n"
        f"#define TL_S4_LOW_LATENCY {1 if low_latency else 0}\n"
        f"#define TL_S4_SGLANG_SHARED {1 if sglang_shared else 0}\n"
        f"#define TL_S4_SGLANG_ROUTED_SCALE_BITS {sglang_scale_bits}u\n"
        f"#define TL_S4_USE_SENTINEL {1 if use_sentinel else 0}\n"
        f"#define TL_S4_COMBINE_URMA {1 if combine_urma else 0}\n"
        f"#define TL_S4_DISPATCH_URMA {1 if dispatch_urma else 0}\n"
        f"#define TL_S4_DISPATCH_URMA_EXPERTS {int(dispatch_urma_experts) if dispatch_urma else 0}\n"
        f"#define TL_S4_EXPECTED_WS_BYTES {ws_layout.num_aligned_bytes}ull\n"
        f"#define TL_S4_SOFT_CLAMP {1 if soft_clamp else 0}\n"
        f"#define TL_S4_OPT_META {1 if opt_meta else 0}\n"
        f"#define TL_S4_OPT_DISP {1 if opt_disp else 0}\n"
        f"#define TL_S4_OPT_AIV0_PREREDUCE {1 if opt_aiv0_prereduce else 0}\n"
        f"#define TL_S4_OPT_TAIL_COMB {1 if opt_tail_comb else 0}\n"
        f"#define TL_S4_OPT_REDUCE_STEAL {1 if opt_reduce_steal else 0}\n"
        f"#define TL_S4_OPT_HYBRID_SHARDED_REDUCE {1 if opt_hybrid_sharded_reduce else 0}\n"
        f"#define TL_S4_OPT_SCALAR_DISP_PUB {1 if eff_scalar_disp_pub else 0}\n"
        f"#define TL_S4_OPT_COOP_DISP_AIV0 {int(eff_coop_disp_aiv0)}\n"
        f"#define TL_S4_OPT_COOP_DISP_BLKS {int(opt_coop_disp_blks)}\n"
        f"#define TL_S4_OPT_COOP_DISP_MIN_TOKENS {int(opt_coop_disp_min_tokens)}\n"
        f"#define TL_S4_OPT_COOP_DISP_MAX_TOKENS {int(opt_coop_disp_max_tokens)}\n"
        f"#define TL_S4_EARLY_SHARED_L2 {1 if early_shared_l2 else 0}\n"
        f"#define TL_S4_RMS_SENTINEL_HALF_DB {1 if rms_sentinel_half_db else 0}\n"
        f"#define TL_S4_TRACE_OFFSET {int(trace_offset_bytes)}ull\n"
        f"#define TL_S4_SIM_META_DELAY_CYCLES {int(sim_meta_delay_cycles)}ull\n"
        f"#define TL_S4_SIM_PULL_DELAY_CYCLES {int(sim_pull_delay_cycles)}ull\n"
        f"#define TL_S4_SIM_PUSH_DELAY_CYCLES {int(sim_push_delay_cycles)}ull\n"
        f"#define TL_S4_SIM_TAIL_DELAY_CYCLES {int(sim_tail_delay_cycles)}ull\n"
        + prof_header
        + STAGE4_COMM_SRC
    )

    @tilelang.jit(
        compile_flags=COMPILE_FLAGS
        + [
            "-std=c++20",
            "-fno-strict-aliasing",
            "-mllvm",
            "-enable-hiipu-vf-loop-unroll",
            "-mllvm",
            "-cce-aicore-dcpreload-args=false",
        ],
        pass_configs={"tl.enable_auto_schedule": False, "tl.disable_buffer_init_check": True},
    )
    def _jit_factory():
        # Zero-branch arithmetic stage helpers (1:1 AscendC layout: contiguous L1/L0 slots)
        @T.macro
        def prof_ev(ws_u8, prof_st, tag: int, a0=0, a1=0, a2=0):
            if enable_inst_prof:
                T.call_extern("handle", "tl_mega_s4_prof::event", T.address_of(ws_u8[0]), T.address_of(prof_st[0]), tag, a0, a1, a2)
        @T.macro
        def copy_a_to_l1(src_mat, m0, k0, vm, vk, num_k_c, s_l1, l1a):
            T.call_extern("handle", "tl_mega_s4::aic_copy_a_stage", T.address_of(l1a[0, 0, 0]), s_l1, T.address_of(src_mat[0, 0]), m0, k0, vm, vk, num_k_c)

        @T.macro
        def copy_sh_b_to_l1(sh_w, w_blk, k0, vk, num_k_val, reuse_sh, s_l1, l1b):
            T.call_extern("handle", "tl_mega_s4::aic_copy_shared_b_stage", T.address_of(l1b[0, 0, 0]), s_l1, T.address_of(sh_w[0, 0, 0]), w_blk, k0, vk, num_k_val, reuse_sh)

        @T.macro
        def copy_sfa_row_to_l1(src_sf, m0, sf0, vm, cp, sf_total_c, s_sf, l1_sfa):
            T.call_extern("handle", "tl_mega_s4::aic_copy_sfa_row_stage", T.address_of(l1_sfa[0, 0, 0]), s_sf, T.address_of(src_sf[0, 0]), m0, sf0, vm, cp, sf_total_c)

        @T.macro
        def copy_sfa_col_to_l1(src_sf_blk, blk, sf0, vm, cp, sf_total_c, s_sf, l1_sfa):
            T.call_extern("handle", "tl_mega_s4::aic_copy_sfa_col_stage", T.address_of(l1_sfa[0, 0, 0]), s_sf, T.address_of(src_sf_blk[0, 0, 0]), blk, sf0, vm, cp, sf_total_c)

        @T.macro
        def copy_sfb_to_l1(src_bsf, w_blk, sf0, cp, sf_total_c, sf_reuse, s_sf, l1_sfb):
            T.call_extern("handle", "tl_mega_s4::aic_copy_sfb_stage", T.address_of(l1_sfb[0, 0, 0]), s_sf, T.address_of(src_bsf[0, 0, 0]), w_blk, sf0, cp, sf_total_c, sf_reuse)

        @T.macro
        def load_l0a_and_sfa(is_m128_const: bool, am, km, sf_in, s_l1, s_sf, s_l0a, l1a, l1_sfa, l0a, wait_sf):
            m_fr = am // 16
            wsf = T.Select(wait_sf, 1, 0)
            ev_sf = 3 + s_sf
            T.call_extern(
                "handle",
                "tl_mega_s4::aic_load_l0a_stage<256>" if is_m128_const else "tl_mega_s4::aic_load_l0a_stage<128>",
                T.address_of(l0a[0, 0, 0]),
                s_l0a,
                T.address_of(l1a[0, 0, 0]),
                s_l1,
                T.address_of(l1_sfa[0, 0, 0]),
                s_sf,
                m_fr,
                km,
                sf_in,
                wsf,
                ev_sf,
            )

        @T.macro
        def load_l0b_and_mad(is_m128_const: bool, am, n0, km, sf_in, s_l1, s_sf, s_l0a, s_l0b, is_first_k, is_last_k, l1b, l1_sfb, l0a, l0b, l0c_cur):
            uf = T.Select(is_last_k, 3, 2)
            clr = T.Select(is_first_k, 1, 0)
            T.call_extern(
                "handle",
                "tl_mega_s4::aic_load_l0b_and_mad_stage<256>" if is_m128_const else "tl_mega_s4::aic_load_l0b_and_mad_stage<128>",
                T.address_of(l0c_cur[0, 0]),
                T.address_of(l0a[0, 0, 0]),
                s_l0a,
                T.address_of(l0b[0, 0, 0]),
                s_l0b,
                T.address_of(l1b[0, 0, 0]),
                s_l1,
                T.address_of(l1_sfb[0, 0, 0]),
                s_sf,
                n0,
                km,
                sf_in,
                am,
                uf,
                clr,
            )

        @T.macro
        def store_l0c_epilogue(
            is_l1_const: bool,
            is_m128_const: bool,
            n_sub_c: int,
            is_shared,
            vm,
            am,
            in_m0_sh,
            in_m0_r,
            n_blk_c,
            pool_blk,
            num_sh_m_blks,
            num_issued,
            aic_stage,
            ws_u8,
            rank_idx,
            l0c_cur,
            ub_accum,
            sh_out_cur,
            r_out_cur,
            aic_prof,
        ):
            if (not is_l1_const) and (n_sub_c == 0) and (is_shared == 0):
                prof_ev(ws_u8, aic_prof, 16, pool_blk, n_blk_c, 0)
                T.call_extern(
                    "handle",
                    "tl_mega_s4::aic_wait_ring_output",
                    T.address_of(ws_u8[0]),
                    rank_idx,
                    num_sh_m_blks,
                    pool_blk,
                )
                prof_ev(ws_u8, aic_prof, 17, pool_blk, n_blk_c, 0)
            if enable_inst_prof:
                if num_issued < prof_k_sample_tasks:
                    prof_ev(ws_u8, aic_prof, 34, 1 if is_l1_const else 0, n_sub_c, pool_blk)
            if is_l1_const:
                step0 = vm if is_m128_const else T.min(STORE_BLOCK_M, vm)
                s0 = aic_stage[5]
                s1 = 1 - s0
                if s0 == 0:
                    if n_sub_c == 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 0)
                    T.copy(
                        l0c_cur[0:step0, 0:MAD_N],
                        ub_accum[0, 0:step0, n_sub_c * MAD_N : (n_sub_c + 1) * MAD_N],
                        l0_pitch=am // 16,
                        unit_flag_ctrl=3,
                        sub_blockid=1,
                    )
                    if n_sub_c == 1:
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 0)
                else:
                    if n_sub_c == 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 1)
                    T.copy(
                        l0c_cur[0:step0, 0:MAD_N],
                        ub_accum[1, 0:step0, n_sub_c * MAD_N : (n_sub_c + 1) * MAD_N],
                        l0_pitch=am // 16,
                        unit_flag_ctrl=3,
                        sub_blockid=1,
                    )
                    if n_sub_c == 1:
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 1)
                if is_m128_const:
                    if n_sub_c == 1:
                        aic_stage[5] = s1
                else:
                    if vm > STORE_BLOCK_M:
                        step1 = vm - STORE_BLOCK_M
                        if s1 == 0:
                            if n_sub_c == 0:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 0)
                            T.call_extern(
                                "handle",
                                "tl_mega_s4::aic_copy_l0c_to_ub_m128",
                                T.address_of(ub_accum[0, 0, n_sub_c * MAD_N]),
                                T.address_of(l0c_cur[0, 0]),
                                step1,
                                am,
                            )
                            if n_sub_c == 1:
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 0)
                        else:
                            if n_sub_c == 0:
                                T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 1)
                            T.call_extern(
                                "handle",
                                "tl_mega_s4::aic_copy_l0c_to_ub_m128",
                                T.address_of(ub_accum[1, 0, n_sub_c * MAD_N]),
                                T.address_of(l0c_cur[0, 0]),
                                step1,
                                am,
                            )
                            if n_sub_c == 1:
                                T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 1)
                    else:
                        if n_sub_c == 1:
                            aic_stage[5] = s1
            else:
                fix_s = num_issued & 1
                if n_sub_c == 0:
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 2 + fix_s)
                out_col = n_blk_c * BLOCK_N + n_sub_c * MAD_N
                if is_shared == 1:
                    T.copy(
                        l0c_cur[0:vm, 0:MAD_N],
                        sh_out_cur[in_m0_sh : in_m0_sh + vm, out_col : out_col + MAD_N],
                        l0_pitch=am // 16,
                        unit_flag_ctrl=3,
                        l2_cache_ctrl="NORMAL_FV",
                    )
                else:
                    T.copy(
                        l0c_cur[0:vm, 0:MAD_N],
                        r_out_cur[in_m0_r : in_m0_r + vm, out_col : out_col + MAD_N],
                        l0_pitch=am // 16,
                        unit_flag_ctrl=3,
                        l2_cache_ctrl="NORMAL_FV",
                    )
                if n_sub_c == 1:
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 2 + fix_s)
            if enable_inst_prof:
                if num_issued < prof_k_sample_tasks:
                    T.call_extern("handle", "tl_mega_s4_prof::sync_fix_to_s")
                    prof_ev(ws_u8, aic_prof, 35, 1 if is_l1_const else 0, n_sub_c, pool_blk)

        @T.macro
        def run_aic_k_loop(
            is_l1_const: bool,
            is_m128_const: bool,
            num_k_blks_c: int,
            sf_total_c: int,
            is_shared,
            valid_m,
            aligned_m,
            pool_blk,
            n_blk,
            w_blk,
            sf_reuse,
            in_blk,
            num_sh_m_blks,
            num_l1_n_blks,
            reuse_sh,
            aic_stage,
            num_issued,
            ws_u8,
            num_tokens,
            rank_idx,
            sh_x_cur,
            sh_sf_cur,
            r_x_cur,
            r_sf_cur,
            sh_w_cur,
            sh_w_sf_cur,
            r_w_sf_cur,
            sh_out_cur,
            r_out_cur,
            ub_accum,
            l1a,
            l1b,
            l1_sfa,
            l1_sfb,
            l0a,
            l0b,
            l0c_0,
            l0c_1,
            aic_prof,
        ):
            in_blk_sh = T.min(T.max(in_blk, 0), SH_M_BLKS - 1)
            in_blk_r = T.min(T.max(in_blk, 0), RING_BLKS - 1)
            in_m0_sh = in_blk_sh * BLOCK_M
            in_m0_r = in_blk_r * BLOCK_M
            n_blk_c = T.min(T.max(n_blk, 0), N2_BLKS - 1)
            w_blk_sh = T.min(T.max(w_blk, 0), (SH_N1_BLKS if is_l1_const else N2_BLKS) - 1)
            w_blk_r = T.min(T.max(w_blk, 0), (E_local * (N1_BLKS if is_l1_const else N2_BLKS)) - 1)
            k_const_elems = num_k_blks_c * BLOCK_K
            s_l1 = T.alloc_var("int32", init=aic_stage[0])
            s_sf = T.alloc_var("int32", init=aic_stage[1])
            s_l0a = T.alloc_var("int32", init=aic_stage[2])
            s_l0b = T.alloc_var("int32", init=aic_stage[3])
            wait_l0a = T.alloc_var("int32", init=aic_stage[4])

            for kb in T.serial(num_k_blks_c):
                k0 = kb * BLOCK_K
                sf_pair = kb * 4
                num_cp = T.min(SF_CHUNK, sf_total_c - sf_pair)
                is_sf_load = (kb & 7) == 0
                ev_l1 = T.min(T.max(s_l1, 0), 2)
                ev_sf = 3 + T.min(T.max(s_sf, 0), 3)
                sample_kb = (num_issued < prof_k_sample_tasks) and ((kb < 2) or (kb == num_k_blks_c - 1)) if enable_inst_prof else False

                # 1. Shared B prefetch (before wait_for_block!)
                if is_shared == 1:
                    if enable_inst_prof:
                        if sample_kb:
                            prof_ev(ws_u8, aic_prof, 20, kb, w_blk_sh, s_l1)
                    T.ascend_wait_flag("MTE1_MTE2", ev_l1)
                    copy_sh_b_to_l1(sh_w_cur, w_blk_sh, k0, BLOCK_K, k_const_elems, reuse_sh, s_l1, l1b)
                    if enable_inst_prof:
                        if sample_kb:
                            T.call_extern("handle", "tl_mega_s4_prof::sync_mte2_to_s")
                            prof_ev(ws_u8, aic_prof, 21, kb, w_blk_sh, s_l1)

                # 2. Weight SF prefetch (once per 32 SF-pairs = 8 K-blocks, before wait_for_block!)
                if is_sf_load:
                    if enable_inst_prof:
                        if sample_kb:
                            prof_ev(ws_u8, aic_prof, 22, kb, s_sf, is_shared)
                    T.ascend_wait_flag("MTE1_MTE2", ev_sf)
                    if is_shared == 1:
                        copy_sfb_to_l1(sh_w_sf_cur, w_blk_sh, sf_pair, num_cp, sf_total_c, sf_reuse, s_sf, l1_sfb)
                    else:
                        copy_sfb_to_l1(r_w_sf_cur, w_blk_r, sf_pair, num_cp, sf_total_c, sf_reuse, s_sf, l1_sfb)
                    if enable_inst_prof:
                        if sample_kb:
                            T.call_extern("handle", "tl_mega_s4_prof::sync_mte2_to_s")
                            prof_ev(ws_u8, aic_prof, 23, kb, s_sf, is_shared)

                # 3. Wait for activation readiness on kb == 0 (after weights are already in flight!)
                if kb == 0:
                    if is_shared == 0 or (not is_l1_const):
                        prof_ev(ws_u8, aic_prof, 14, pool_blk, 1 if is_l1_const else 0, is_shared)
                        T.call_extern(
                            "handle",
                            "tl_mega_s4::aic_wait_input",
                            T.address_of(ws_u8[0]),
                            rank_idx,
                            is_shared,
                            1 if is_l1_const else 0,
                            num_sh_m_blks,
                            pool_blk,
                            num_l1_n_blks,
                            num_tokens,
                        )
                        prof_ev(ws_u8, aic_prof, 15, pool_blk, 1 if is_l1_const else 0, is_shared)

                # 4. Activation A & SFA load
                if enable_inst_prof:
                    if sample_kb:
                        prof_ev(ws_u8, aic_prof, 24, kb, s_l1, is_shared)
                if is_shared == 0:
                    T.ascend_wait_flag("MTE1_MTE2", ev_l1)
                if is_shared == 1:
                    copy_a_to_l1(sh_x_cur, in_m0_sh, k0, valid_m, BLOCK_K, k_const_elems, s_l1, l1a)
                else:
                    copy_a_to_l1(r_x_cur, in_m0_r, k0, valid_m, BLOCK_K, k_const_elems, s_l1, l1a)
                T.ascend_set_flag("MTE2_MTE1", ev_l1)

                if is_sf_load:
                    if is_l1_const:
                        if is_shared == 1:
                            copy_sfa_row_to_l1(sh_sf_cur, in_m0_sh, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa)
                        else:
                            copy_sfa_row_to_l1(r_sf_cur, in_m0_r, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa)
                    else:
                        if is_shared == 1:
                            copy_sfa_col_to_l1(sh_sf_cur, in_blk_sh, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa)
                        else:
                            copy_sfa_col_to_l1(r_sf_cur, in_blk_r, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa)
                    T.ascend_set_flag("MTE2_MTE1", ev_sf)
                if enable_inst_prof:
                    if sample_kb:
                        T.call_extern("handle", "tl_mega_s4_prof::sync_mte2_to_s")
                        prof_ev(ws_u8, aic_prof, 25, kb, s_l1, is_shared)

                # 5. Wait for L1A (and L1B for !is_m128_const; for is_m128_const, overlap L0A load with L1B arrival)
                T.ascend_wait_flag("MTE2_MTE1", ev_l1)
                if not is_m128_const:
                    if is_shared == 0:
                        if enable_inst_prof:
                            if sample_kb:
                                prof_ev(ws_u8, aic_prof, 26, kb, ev_l1, 0)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", ev_l1)
                        if enable_inst_prof:
                            if sample_kb:
                                T.call_extern("handle", "tl_mega_s4_prof::sync_mte1_to_s")
                                prof_ev(ws_u8, aic_prof, 27, kb, ev_l1, 0)

                # 6. Double-buffered L0A/L0B/MAD loop (M128: 1x K=256 substep; M256: 2x K=128 substeps)
                am_k = T.min(aligned_m, 128) if is_m128_const else aligned_m
                vm_k = T.min(valid_m, 128) if is_m128_const else valid_m
                for k_sub in T.serial(1 if is_m128_const else 2):
                    km = 0 if is_m128_const else k_sub * MAD_K
                    sf_in = (kb & 7) * 4 if is_m128_const else (kb & 7) * 4 + k_sub * 2
                    is_first_k = (kb == 0) if is_m128_const else ((kb == 0) and (k_sub == 0))
                    is_last_k = (kb == num_k_blks_c - 1) if is_m128_const else ((kb == num_k_blks_c - 1) and (k_sub == 1))
                    wait_sf_k = is_sf_load if is_m128_const else (is_sf_load and (k_sub == 0))

                    if enable_inst_prof:
                        if sample_kb:
                            prof_ev(ws_u8, aic_prof, 28, kb, k_sub, s_l0a)
                    if wait_l0a == 1:
                        T.ascend_wait_flag("M_MTE1", T.min(T.max(s_l0b, 0), 1))
                    load_l0a_and_sfa(is_m128_const, am_k, km, sf_in, s_l1, s_sf, s_l0a, l1a, l1_sfa, l0a, wait_sf_k)
                    if enable_inst_prof:
                        if sample_kb:
                            T.call_extern("handle", "tl_mega_s4_prof::sync_mte1_to_s")
                            prof_ev(ws_u8, aic_prof, 29, kb, k_sub, s_l0a)
                    if is_m128_const:
                        if is_shared == 0:
                            T.ascend_set_flag("MTE1_MTE2", ev_l1)
                            if enable_inst_prof:
                                if sample_kb:
                                    prof_ev(ws_u8, aic_prof, 26, kb, ev_l1, 1)
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", ev_l1)
                            if enable_inst_prof:
                                if sample_kb:
                                    T.call_extern("handle", "tl_mega_s4_prof::sync_mte1_to_s")
                                    prof_ev(ws_u8, aic_prof, 27, kb, ev_l1, 1)

                    # N-substep 0 (cols 0..127 -> l0c_0)
                    if enable_inst_prof:
                        if sample_kb:
                            prof_ev(ws_u8, aic_prof, 30, kb, k_sub, s_l0b)
                    if wait_l0a == 0:
                        T.ascend_wait_flag("M_MTE1", T.min(T.max(s_l0b, 0), 1))
                    load_l0b_and_mad(is_m128_const, am_k, 0, km, sf_in, s_l1, s_sf, s_l0a, s_l0b, is_first_k, is_last_k, l1b, l1_sfb, l0a, l0b, l0c_0)
                    if enable_inst_prof:
                        if sample_kb:
                            T.call_extern("handle", "tl_mega_s4_prof::sync_m_to_s")
                            prof_ev(ws_u8, aic_prof, 31, kb, k_sub, s_l0b)
                    s_l0b = 1 - s_l0b
                    if is_last_k:
                        store_l0c_epilogue(
                            is_l1_const, is_m128_const, 0, is_shared, vm_k, am_k, in_m0_sh, in_m0_r, n_blk_c, pool_blk,
                            num_sh_m_blks, num_issued, aic_stage, ws_u8, rank_idx, l0c_0, ub_accum, sh_out_cur, r_out_cur, aic_prof,
                        )

                    # N-substep 1 (cols 128..255 -> l0c_1)
                    if enable_inst_prof:
                        if sample_kb:
                            prof_ev(ws_u8, aic_prof, 32, kb, k_sub, s_l0b)
                    T.ascend_wait_flag("M_MTE1", T.min(T.max(s_l0b, 0), 1))
                    load_l0b_and_mad(is_m128_const, am_k, MAD_N, km, sf_in, s_l1, s_sf, s_l0a, s_l0b, is_first_k, is_last_k, l1b, l1_sfb, l0a, l0b, l0c_1)
                    if enable_inst_prof:
                        if sample_kb:
                            T.call_extern("handle", "tl_mega_s4_prof::sync_m_to_s")
                            prof_ev(ws_u8, aic_prof, 33, kb, k_sub, s_l0b)
                    s_l0b = 1 - s_l0b
                    if is_last_k:
                        store_l0c_epilogue(
                            is_l1_const, is_m128_const, 1, is_shared, vm_k, am_k, in_m0_sh, in_m0_r, n_blk_c, pool_blk,
                            num_sh_m_blks, num_issued, aic_stage, ws_u8, rank_idx, l0c_1, ub_accum, sh_out_cur, r_out_cur, aic_prof,
                        )

                    wait_l0a = 0
                    s_l0a = 1 - s_l0a

                # 7. Release L1A / L1B / SF credits
                if is_m128_const:
                    if is_shared == 0:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", ev_l1)
                    else:
                        T.ascend_set_flag("MTE1_MTE2", ev_l1)
                else:
                    if is_shared == 0:
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", ev_l1)
                    T.ascend_set_flag("MTE1_MTE2", ev_l1)
                s_l1 = T.Select(s_l1 == 2, 0, s_l1 + 1)
                if ((kb & 7) == 7) or (kb == num_k_blks_c - 1):
                    T.ascend_set_flag("MTE1_MTE2", ev_sf)
                    s_sf = (s_sf + 1) & 3

            aic_stage[0] = s_l1
            aic_stage[1] = s_sf
            aic_stage[2] = s_l0a
            aic_stage[3] = s_l0b
            aic_stage[4] = wait_l0a

        @T.macro
        def run_aic_task(
            is_l1_const: bool,
            num_k_blks_c: int,
            sf_total_c: int,
            is_shared,
            valid_m,
            aligned_m,
            pool_blk,
            n_blk,
            w_blk,
            sf_reuse,
            in_blk,
            num_sh_m_blks,
            num_l1_n_blks,
            reuse_sh,
            aic_stage,
            num_issued,
            ws_u8,
            num_tokens,
            rank_idx,
            sh_x_cur,
            sh_sf_cur,
            r_x_cur,
            r_sf_cur,
            sh_w_cur,
            sh_w_sf_cur,
            r_w_sf_cur,
            sh_out_cur,
            r_out_cur,
            ub_accum,
            l1a,
            l1b,
            l1_sfa,
            l1_sfb,
            l0a,
            l0b,
            l0c_0,
            l0c_1,
            aic_prof,
        ):
            if valid_m <= 128:
                run_aic_k_loop(
                    is_l1_const, True, num_k_blks_c, sf_total_c,
                    is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                    num_sh_m_blks, num_l1_n_blks, reuse_sh, aic_stage, num_issued, ws_u8, num_tokens, rank_idx,
                    sh_x_cur, sh_sf_cur, r_x_cur, r_sf_cur, sh_w_cur, sh_w_sf_cur, r_w_sf_cur,
                    sh_out_cur, r_out_cur, ub_accum, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0c_0, l0c_1, aic_prof,
                )
            else:
                run_aic_k_loop(
                    is_l1_const, False, num_k_blks_c, sf_total_c,
                    is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                    num_sh_m_blks, num_l1_n_blks, reuse_sh, aic_stage, num_issued, ws_u8, num_tokens, rank_idx,
                    sh_x_cur, sh_sf_cur, r_x_cur, r_sf_cur, sh_w_cur, sh_w_sf_cur, r_w_sf_cur,
                    sh_out_cur, r_out_cur, ub_accum, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0c_0, l0c_1, aic_prof,
                )

        @T.macro
        def run_stage4_kernel(
            ws_u8,
            peer_offsets,
            in_x,
            in_x_sf,
            r_l1_x,
            r_l1_sf,
            r_l2_x,
            r_l2_sf,
            r_out,
            sh_l2_x,
            sh_l2_sf,
            sh_out,
            w1_nz,
            w1_sf,
            w2_nz,
            w2_sf,
            sh_w1_nz,
            sh_w1_sf,
            sh_w2_nz,
            sh_w2_sf,
            rms_weight,
            output,
            cum_stats,
            num_tokens,
            rank_idx,
            activation_clamp,
            rms_eps,
            urma_channels_addr,
            urma_rows,
        ):
            with T.Kernel(num_ai_cores) as block_idx:
                T.import_source(header_src)

                # Keep TileLang's dynamic UB allocation at 192 KiB (ub_accum=128 KiB + ub_v_scratch=64 KiB)
                # for both Prefill and Decode to stay below ACL's 256 KiB static+dynamic UB cap.
                # During AIV0's weight loop, Decode addresses the full 256 KiB UB ([0..128K) = 4x32K FP4,
                # [128K..256K) = 2x64K NZ) via aiv0_*_stage helpers, matching AscendC 1:1.
                ub_accum = T.alloc_shared((2, STORE_BLOCK_M, BLOCK_N), "bfloat16")
                ub_v_scratch = T.alloc_shared((V_SCRATCH_BYTES,), "uint8")

                # L1 (exact 512 KiB): 3x64K A [0..192K), 3x64K B [192K..384K), 4x16K SFA [384K..448K), 4x16K SFB [448K..512K)
                l1a = T.alloc_l1((3, BLOCK_M, BLOCK_K), "float8_e4m3fn")
                l1b = T.alloc_l1((3, BLOCK_N, BLOCK_K), "float8_e4m3fn")
                l1_sfa = T.alloc_l1((4, BLOCK_M, SF_CHUNK), "uint16")
                l1_sfb = T.alloc_l1((4, BLOCK_N, SF_CHUNK), "uint16")

                # ===========================================================
                # AIC: Persistent Manual-Schedule 4-GEMM Pipeline
                # ===========================================================
                with T.Cube():
                    # Physical L0A (2x32 KiB), L0B (2x32 KiB), L0C (2x128 KiB) — reused across M128xK256 and M256xK128!
                    l0a = T.alloc_l0a((2, MAD_M, MAD_K), "float8_e4m3fn")
                    l0b = T.alloc_l0b((2, 128, 256), "float8_e4m3fn")
                    l0c_0 = T.alloc_l0c((BLOCK_M, MAD_N), "float32")
                    l0c_1 = T.alloc_l0c((BLOCK_M, MAD_N), "float32")

                    aic_st = T.alloc_local((16,), "int64")
                    aic_prof = T.alloc_local((6,), "int64") if enable_inst_prof else aic_st
                    meta = T.alloc_local((13,), "int32")
                    if enable_inst_prof:
                        T.call_extern("handle", "tl_mega_s4_prof::init", T.address_of(ws_u8[0]), T.address_of(aic_prof[0]), 0, block_idx)
                    T.call_extern("handle", "tl_mega_s4::aic_init", T.address_of(aic_st[0]))
                    prof_ev(ws_u8, aic_prof, 1, 0, 0, 0)

                    # Initial reuse credits (exact 1:1 with mega_moe.hpp lines 508-510)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.ascend_set_flag("M_MTE1", 1)
                    T.ascend_set_flag("MTE1_MTE2", 0)
                    T.ascend_set_flag("MTE1_MTE2", 1)
                    T.ascend_set_flag("MTE1_MTE2", 2)
                    T.ascend_set_flag("MTE1_MTE2", 3)
                    T.ascend_set_flag("MTE1_MTE2", 4)
                    T.ascend_set_flag("MTE1_MTE2", 5)
                    T.ascend_set_flag("MTE1_MTE2", 6)

                    aic_stage = T.alloc_local((6,), "int32")
                    aic_stage[0] = 0  # s_l1
                    aic_stage[1] = 0  # s_sf
                    aic_stage[2] = 0  # s_l0a
                    aic_stage[3] = 0  # s_l0b
                    aic_stage[4] = 1  # wait_before_l0a
                    aic_stage[5] = 0  # l1_ub_stage
                    num_issued = T.alloc_var("int32", init=0)
                    has_task = T.alloc_var("int32", init=1)

                    while has_task == 1:
                        if enable_inst_prof:
                            has_task = T.call_extern(
                                "int32",
                                "tl_mega_s4::aic_next_task",
                                T.address_of(ws_u8[0]),
                                T.address_of(aic_st[0]),
                                num_tokens,
                                block_idx,
                                T.address_of(meta[0]),
                                T.address_of(aic_prof[0]),
                            )
                        else:
                            has_task = T.call_extern(
                                "int32",
                                "tl_mega_s4::aic_next_task",
                                T.address_of(ws_u8[0]),
                                T.address_of(aic_st[0]),
                                num_tokens,
                                block_idx,
                                T.address_of(meta[0]),
                            )
                        if has_task == 1:
                            is_shared = meta[0]
                            is_linear1 = meta[1]
                            valid_m = T.min(T.max(meta[2], 1), BLOCK_M)
                            m_fracs = T.min(T.max((valid_m + 15) // 16, 1), 16)
                            aligned_m = m_fracs * 16
                            pool_blk = meta[3]
                            n_blk = meta[4]
                            w_blk = meta[5]
                            sf_reuse = meta[6]
                            in_blk = meta[7]
                            first_handoff = meta[8]
                            num_sh_m_blks = meta[9]
                            num_l1_n_blks = meta[10]
                            reuse_sh = meta[11]

                            # Hand L1B over to AIV0 on the first routed task, and reclaim L1B back to MTE2
                            # when transitioning from routed tasks back to Shared Linear 2 (Decode).
                            if first_handoff == 1:
                                prof_ev(ws_u8, aic_prof, 18, 1, num_issued, 0)
                                aic_stage[0] = 0
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 0)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 1)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 2)
                            if first_handoff == 2:
                                prof_ev(ws_u8, aic_prof, 18, 2, num_issued, 0)
                                T.ascend_wait_flag("MTE1_MTE2", 0)
                                T.ascend_wait_flag("MTE1_MTE2", 1)
                                T.ascend_wait_flag("MTE1_MTE2", 2)
                                T.ascend_set_flag("MTE1_MTE2", 0)
                                T.ascend_set_flag("MTE1_MTE2", 1)
                                T.ascend_set_flag("MTE1_MTE2", 2)

                            prof_ev(ws_u8, aic_prof, 12, is_shared * 2 + is_linear1, pool_blk, valid_m)
                            if is_linear1 == 1:
                                run_aic_task(
                                    True, hidden // BLOCK_K, SF_H,
                                    is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                                    num_sh_m_blks, num_l1_n_blks, reuse_sh, aic_stage, num_issued, ws_u8, num_tokens, rank_idx,
                                    in_x, in_x_sf, r_l1_x, r_l1_sf, sh_w1_nz, sh_w1_sf, w1_sf,
                                    sh_out, r_out, ub_accum, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0c_0, l0c_1, aic_prof,
                                )
                            else:
                                run_aic_task(
                                    False, intermediate_hidden // BLOCK_K, SF_I,
                                    is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                                    num_sh_m_blks, num_l1_n_blks, reuse_sh, aic_stage, num_issued, ws_u8, num_tokens, rank_idx,
                                    sh_l2_x, sh_l2_sf, r_l2_x, r_l2_sf, sh_w2_nz, sh_w2_sf, w2_sf,
                                    sh_out, r_out, ub_accum, l1a, l1b, l1_sfa, l1_sfb, l0a, l0b, l0c_0, l0c_1, aic_prof,
                                )

                            num_issued = num_issued + 1
                            T.call_extern("handle", "tl_mega_s4::aic_store_issued", T.address_of(ws_u8[0]), block_idx, num_issued)
                            prof_ev(ws_u8, aic_prof, 13, is_shared * 2 + is_linear1, pool_blk, n_blk)

                    if enable_inst_prof:
                        T.call_extern("handle", "tl_mega_s4::aic_cleanup", T.address_of(ws_u8[0]), block_idx, num_tokens, meta[12], T.address_of(aic_prof[0]))
                        T.call_extern("handle", "tl_mega_s4_prof::finalize", T.address_of(ws_u8[0]), T.address_of(aic_prof[0]))
                    else:
                        T.call_extern("handle", "tl_mega_s4::aic_cleanup", T.address_of(ws_u8[0]), block_idx, num_tokens, meta[12])

                # ===========================================================
                # AIV0 (sid == 0) & AIV1 (sid == 1)
                # ===========================================================
                with T.Vector() as sid:
                    if sid == 0:
                        # AIV0 UB (192 KiB dynamic alloc = zero ACL 107000; full 256 KiB used during weight loop):
                        #   Prefill: [0..128K)=4x32K FP4, [128K..192K)=1x64K NZ, [192K..256K)=early reduce
                        #   Decode : [0..128K)=4x32K FP4, [128K..256K)=2x64K NZ (1:1 AscendC full 4xFP4 + 2xNZ)
                        ub_nz = T.view(ub_v_scratch, (1, BLOCK_N, BLOCK_K), dtype="uint8")
                        ub_fp4_i8 = T.view(ub_accum, (NUM_FP4_STAGES, FP4_STAGE_BYTES), dtype="int8")

                        aiv0_st = T.alloc_local((96 + num_ranks,), "int64")
                        aiv0_prof = T.alloc_local((6,), "int64") if enable_inst_prof else aiv0_st
                        v0_meta = T.alloc_local((4,), "int32")

                        if enable_inst_prof:
                            T.call_extern("handle", "tl_mega_s4_prof::init", T.address_of(ws_u8[0]), T.address_of(aiv0_prof[0]), 1, block_idx)
                        prof_ev(ws_u8, aiv0_prof, 50, block_idx, num_tokens, 0)

                        if enable_inst_prof:
                            if combine_urma and dispatch_urma:
                                num_routed_m_blks = T.call_extern(
                                    "int32",
                                    "tl_mega_s4::aiv0_init_and_metadata",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(peer_offsets[0]),
                                    T.address_of(cum_stats[0]),
                                    T.address_of(aiv0_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    urma_channels_addr,
                                    T.address_of(aiv0_prof[0]),
                                )
                            else:
                                num_routed_m_blks = T.call_extern(
                                    "int32",
                                    "tl_mega_s4::aiv0_init_and_metadata",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(peer_offsets[0]),
                                    T.address_of(cum_stats[0]),
                                    T.address_of(aiv0_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    T.int64(0),
                                    T.address_of(aiv0_prof[0]),
                                )
                        elif combine_urma and dispatch_urma:
                            num_routed_m_blks = T.call_extern(
                                "int32",
                                "tl_mega_s4::aiv0_init_and_metadata",
                                T.address_of(ws_u8[0]),
                                T.address_of(peer_offsets[0]),
                                T.address_of(cum_stats[0]),
                                T.address_of(aiv0_st[0]),
                                num_tokens,
                                rank_idx,
                                block_idx,
                                urma_channels_addr,
                            )
                        else:
                            num_routed_m_blks = T.call_extern(
                                "int32",
                                "tl_mega_s4::aiv0_init_and_metadata",
                                T.address_of(ws_u8[0]),
                                T.address_of(peer_offsets[0]),
                                T.address_of(cum_stats[0]),
                                T.address_of(aiv0_st[0]),
                                num_tokens,
                                rank_idx,
                                block_idx,
                            )

                        # Initialize UB reuse credits (4x FP4 stages for both Prefill & Decode; 2x NZ stages for Decode)
                        T.ascend_set_flag("V_MTE2", 0)
                        T.ascend_set_flag("V_MTE2", 1)
                        T.ascend_set_flag("V_MTE2", 2)
                        T.ascend_set_flag("V_MTE2", 3)
                        T.ascend_set_flag("MTE3_V", 0)
                        if low_latency:
                            T.ascend_set_flag("MTE3_V", 1)

                        s_fp4 = T.alloc_var("int32", init=0)
                        s_l1b = T.alloc_var("int32", init=0)
                        v0_stages = T.alloc_local((3,), "int32")
                        v0_stages[0] = 0
                        v0_stages[1] = 0
                        v0_stages[2] = 0
                        v0_has_task = T.alloc_var("int32", init=1)
                        v0_task_idx = T.alloc_var("int32", init=0)

                        while v0_has_task == 1:
                            v0_has_task = T.call_extern(
                                "int32",
                                "tl_mega_s4::aiv0_next_task",
                                T.address_of(ws_u8[0]),
                                T.address_of(aiv0_st[0]),
                                num_tokens,
                                num_routed_m_blks,
                                block_idx,
                                T.address_of(v0_meta[0]),
                            )
                            if v0_has_task == 1:
                                v0_is_l1 = v0_meta[0]
                                v0_num_k = v0_meta[1]
                                v0_w_blk = v0_meta[2]
                                v0_l2_hint = v0_meta[3]
                                prof_ev(ws_u8, aiv0_prof, 52, v0_is_l1, v0_w_blk, v0_num_k)
                                if low_latency:
                                    # Decode high-perf path: 256B-striped kInterleaveNZ + decoupled 8-vec cast + hoisted K-loop
                                    if enable_inst_prof:
                                        v0_sample_k = T.Select(v0_task_idx < prof_k_sample_tasks, 1, 0)
                                        if v0_is_l1 == 1:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_process_task_ll",
                                                T.address_of(l1b[0, 0, 0]),
                                                T.address_of(w1_nz[0, 0, 0]),
                                                v0_w_blk,
                                                hidden,
                                                v0_l2_hint,
                                                T.address_of(v0_stages[0]),
                                                T.address_of(ws_u8[0]),
                                                T.address_of(aiv0_prof[0]),
                                                v0_sample_k,
                                            )
                                        else:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_process_task_ll",
                                                T.address_of(l1b[0, 0, 0]),
                                                T.address_of(w2_nz[0, 0, 0]),
                                                v0_w_blk,
                                                intermediate_hidden,
                                                v0_l2_hint,
                                                T.address_of(v0_stages[0]),
                                                T.address_of(ws_u8[0]),
                                                T.address_of(aiv0_prof[0]),
                                                v0_sample_k,
                                            )
                                    elif v0_is_l1 == 1:
                                        T.call_extern(
                                            "handle",
                                            "tl_mega_s4::aiv0_process_task_ll",
                                            T.address_of(l1b[0, 0, 0]),
                                            T.address_of(w1_nz[0, 0, 0]),
                                            v0_w_blk,
                                            hidden,
                                            v0_l2_hint,
                                            T.address_of(v0_stages[0]),
                                        )
                                    else:
                                        T.call_extern(
                                            "handle",
                                            "tl_mega_s4::aiv0_process_task_ll",
                                            T.address_of(l1b[0, 0, 0]),
                                            T.address_of(w2_nz[0, 0, 0]),
                                            v0_w_blk,
                                            intermediate_hidden,
                                            v0_l2_hint,
                                            T.address_of(v0_stages[0]),
                                        )
                                else:
                                    v0_k_blks = v0_num_k // BLOCK_K
                                    for kb in T.serial(v0_k_blks):
                                        k0 = kb * BLOCK_K
                                        ev_fp4 = T.min(T.max(s_fp4, 0), 3)
                                        ev_l1b = T.min(T.max(s_l1b, 0), 2)
                                        T.ascend_wait_flag("V_MTE2", ev_fp4)
                                        if v0_is_l1 == 1:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_load_fp4_stage",
                                                ev_fp4,
                                                T.address_of(w1_nz[0, 0, 0]),
                                                v0_w_blk,
                                                k0,
                                                BLOCK_K,
                                                hidden,
                                                v0_l2_hint,
                                            )
                                        else:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_load_fp4_stage",
                                                ev_fp4,
                                                T.address_of(w2_nz[0, 0, 0]),
                                                v0_w_blk,
                                                k0,
                                                BLOCK_K,
                                                intermediate_hidden,
                                                v0_l2_hint,
                                            )
                                        T.ascend_set_flag("MTE2_V", ev_fp4)

                                        T.ascend_wait_flag("MTE2_V", ev_fp4)
                                        T.ascend_wait_flag("MTE3_V", 0)
                                        tl_s4_dequant_fp4_to_fp8_ub(
                                            ub_fp4_i8, ev_fp4, ub_nz, 0, 1, FP4_STAGE_BYTES,
                                        )
                                        T.ascend_set_flag("V_MTE2", ev_fp4)
                                        T.ascend_set_flag("V_MTE3", 0)

                                        T.ascend_wait_flag("V_MTE3", 0)
                                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", ev_l1b)
                                        T.call_extern("handle", "tl_mega_s4::aiv0_copy_nz_to_l1b_stage", T.address_of(l1b[0, 0, 0]), s_l1b, 0)
                                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", ev_l1b)
                                        T.ascend_set_flag("MTE3_V", 0)

                                        s_fp4 = (s_fp4 + 1) & 3
                                        s_l1b = T.Select(s_l1b == 2, 0, s_l1b + 1)

                                        # Interleave 1 early streaming Combine Reduce + RMSNorm step per K-block (Prefill only)
                                        T.call_extern(
                                            "handle",
                                            "tl_mega_s4::aiv0_early_reduce",
                                            T.address_of(ws_u8[0]),
                                            T.address_of(output[0, 0]),
                                            T.address_of(rms_weight[0]),
                                            T.address_of(aiv0_st[0]),
                                            num_tokens,
                                            rms_eps,
                                        )
                                prof_ev(ws_u8, aiv0_prof, 53, v0_is_l1, v0_w_blk, v0_num_k)
                                v0_task_idx = v0_task_idx + 1

                        if low_latency:
                            # Final reduction reuses the NZ storage after both L1 copies finish.
                            T.ascend_wait_flag("MTE3_V", 0)
                            T.ascend_wait_flag("MTE3_V", 1)
                        prof_ev(ws_u8, aiv0_prof, 62, block_idx, 0, 0)
                        if enable_inst_prof:
                            T.call_extern(
                                "handle",
                                "tl_mega_s4::aiv0_final_reduce",
                                T.address_of(ws_u8[0]),
                                T.address_of(output[0, 0]),
                                T.address_of(rms_weight[0]),
                                T.address_of(aiv0_st[0]),
                                num_tokens,
                                rank_idx,
                                block_idx,
                                rms_eps,
                                T.address_of(aiv0_prof[0]),
                            )
                            prof_ev(ws_u8, aiv0_prof, 63, block_idx, 0, 0)
                            T.call_extern("handle", "tl_mega_s4_prof::finalize", T.address_of(ws_u8[0]), T.address_of(aiv0_prof[0]))
                        else:
                            T.call_extern(
                                "handle",
                                "tl_mega_s4::aiv0_final_reduce",
                                T.address_of(ws_u8[0]),
                                T.address_of(output[0, 0]),
                                T.address_of(rms_weight[0]),
                                T.address_of(aiv0_st[0]),
                                num_tokens,
                                rank_idx,
                                block_idx,
                                rms_eps,
                            )
                    else:
                        # AIV1: UB [0..128K) = ub_accum, [128K..128.5K) = ub_rw_f32[0..127], [128.5K..129.5K) = ub_sf_i16[256..767]
                        ub_rw_f32 = T.view(ub_v_scratch, (V_SCRATCH_BYTES // 4,), dtype="float32")
                        ub_sf_i16 = T.view(ub_v_scratch, (V_SCRATCH_BYTES // 2,), dtype="int16")

                        aiv1_st = T.alloc_local((96 + num_ranks,), "int64")
                        aiv1_prof = T.alloc_local((6,), "int64") if enable_inst_prof else aiv1_st
                        epi_meta = T.alloc_local((8,), "int32")

                        if enable_inst_prof:
                            T.call_extern("handle", "tl_mega_s4_prof::init", T.address_of(ws_u8[0]), T.address_of(aiv1_prof[0]), 2, block_idx)
                        if combine_urma:
                            if enable_inst_prof:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_init",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(peer_offsets[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    block_idx,
                                    rank_idx,
                                    urma_channels_addr,
                                    T.address_of(aiv1_prof[0]),
                                )
                            else:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_init",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(peer_offsets[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    block_idx,
                                    rank_idx,
                                    urma_channels_addr,
                                )
                        else:
                            if enable_inst_prof:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_init",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(peer_offsets[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    block_idx,
                                    T.address_of(aiv1_prof[0]),
                                )
                            else:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_init",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(peer_offsets[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    block_idx,
                                )

                        v1_done = T.alloc_var("int32", init=0)
                        while v1_done == 0:
                            if enable_inst_prof:
                                epi_ready = T.call_extern(
                                    "int32",
                                    "tl_mega_s4::aiv1_poll_epilogue",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    T.address_of(epi_meta[0]),
                                    T.address_of(aiv1_prof[0]),
                                )
                            else:
                                epi_ready = T.call_extern(
                                    "int32",
                                    "tl_mega_s4::aiv1_poll_epilogue",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    T.address_of(epi_meta[0]),
                                )
                            if epi_ready == 1:
                                e_sh = epi_meta[0]
                                e_stg = epi_meta[1]
                                e_vm = epi_meta[2]
                                prof_ev(ws_u8, aiv1_prof, 72, e_sh, e_stg, e_vm)
                                if sglang_shared:
                                    # BUG-15b: Use standard +0x001FFFFF UE8M0 round-up quantizer (sglang_quant=False)
                                    # to eliminate floor-UE8M0 + hard +/-448.0 flat-top clipping (-12.49% on [448*2^k, 512*2^k)).
                                    tl_s4_swiglu_quant_inplace_ub(
                                        ub_accum, e_stg, ub_rw_f32, ub_sf_i16, e_vm, activation_clamp, False, soft_clamp, False
                                    )
                                else:
                                    if e_sh == 1:
                                        tl_s4_swiglu_quant_inplace_ub(
                                            ub_accum, e_stg, ub_rw_f32, ub_sf_i16, e_vm, activation_clamp, False, soft_clamp, False
                                        )
                                    else:
                                        tl_s4_swiglu_quant_inplace_ub(
                                            ub_accum, e_stg, ub_rw_f32, ub_sf_i16, e_vm, activation_clamp, True, soft_clamp, False
                                        )
                                if enable_inst_prof:
                                    T.call_extern("handle", "tl_mega_s4_prof::sync_v_to_s")
                                    prof_ev(ws_u8, aiv1_prof, 73, e_sh, e_stg, e_vm)
                                    prof_ev(ws_u8, aiv1_prof, 74, e_sh, e_stg, e_vm)
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_finish_epilogue_stage",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(aiv1_st[0]),
                                    block_idx,
                                    e_sh,
                                    e_stg,
                                    e_vm,
                                    epi_meta[3],
                                    epi_meta[4],
                                    epi_meta[5],
                                    epi_meta[6],
                                )
                                if enable_inst_prof:
                                    T.call_extern("handle", "tl_mega_s4_prof::sync_mte3_to_s")
                                    prof_ev(ws_u8, aiv1_prof, 75, e_sh, e_stg, e_vm)
                            if enable_inst_prof:
                                v1_done = T.call_extern(
                                    "int32",
                                    "tl_mega_s4::aiv1_tick_comm",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(output[0, 0]),
                                    T.address_of(rms_weight[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    rms_eps,
                                    T.address_of(aiv1_prof[0]),
                                )
                            else:
                                v1_done = T.call_extern(
                                    "int32",
                                    "tl_mega_s4::aiv1_tick_comm",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(output[0, 0]),
                                    T.address_of(rms_weight[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    rms_eps,
                                )

                        prof_ev(ws_u8, aiv1_prof, 102, block_idx, 0, 0)
                        if combine_urma:
                            if enable_inst_prof:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_final_reduce",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(output[0, 0]),
                                    T.address_of(rms_weight[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    rms_eps,
                                    T.address_of(urma_rows[0]),
                                    T.address_of(aiv1_prof[0]),
                                )
                            else:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_final_reduce",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(output[0, 0]),
                                    T.address_of(rms_weight[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    rms_eps,
                                    T.address_of(urma_rows[0]),
                                )
                        else:
                            if enable_inst_prof:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_final_reduce",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(output[0, 0]),
                                    T.address_of(rms_weight[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    rms_eps,
                                    T.address_of(aiv1_prof[0]),
                                )
                            else:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_final_reduce",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(output[0, 0]),
                                    T.address_of(rms_weight[0]),
                                    T.address_of(aiv1_st[0]),
                                    num_tokens,
                                    rank_idx,
                                    block_idx,
                                    rms_eps,
                                )
                        if enable_inst_prof:
                            prof_ev(ws_u8, aiv1_prof, 103, block_idx, 0, 0)
                            T.call_extern("handle", "tl_mega_s4_prof::finalize", T.address_of(ws_u8[0]), T.address_of(aiv1_prof[0]))

        if combine_urma:
            @T.prim_func
            def kernel(
                ws_u8: T.Tensor((WS_BYTES,), "uint8"),
                peer_offsets: T.Tensor((num_ranks,), "int64"),
                in_x: T.Tensor((num_max_tokens_per_rank, hidden), "float8_e4m3fn"),
                in_x_sf: T.Tensor((num_max_tokens_per_rank, SF_H), "uint16"),
                r_l1_x: T.Tensor((RING_ROWS, hidden), "float8_e4m3fn"),
                r_l1_sf: T.Tensor((RING_ROWS, SF_H), "uint16"),
                r_l2_x: T.Tensor((RING_ROWS, intermediate_hidden), "float8_e4m3fn"),
                r_l2_sf: T.Tensor((RING_BLKS, SF_I, BLOCK_M), "uint16"),
                r_out: T.Tensor((RING_ROWS, hidden), "bfloat16"),
                sh_l2_x: T.Tensor((PADDED_SH_ROWS, SI), "float8_e4m3fn"),
                sh_l2_sf: T.Tensor((SH_M_BLKS, SF_SI, BLOCK_M), "uint16"),
                sh_out: T.Tensor((num_max_tokens_per_rank, hidden), "bfloat16"),
                w1_nz: T.Tensor((E_local * N1_BLKS, BLOCK_N, hidden // 2), "int8"),
                w1_sf: T.Tensor((E_local * N1_BLKS, SF_H, BLOCK_N), "uint16"),
                w2_nz: T.Tensor((E_local * N2_BLKS, BLOCK_N, intermediate_hidden // 2), "int8"),
                w2_sf: T.Tensor((E_local * N2_BLKS, SF_I, BLOCK_N), "uint16"),
                sh_w1_nz: T.Tensor((SH_N1_BLKS, BLOCK_N, hidden), "float8_e4m3fn"),
                sh_w1_sf: T.Tensor((SH_N1_BLKS, SF_H, BLOCK_N), "uint16"),
                sh_w2_nz: T.Tensor((N2_BLKS, BLOCK_N, SI), "float8_e4m3fn"),
                sh_w2_sf: T.Tensor((N2_BLKS, SF_SI, BLOCK_N), "uint16"),
                rms_weight: T.Tensor((hidden,), "bfloat16"),
                output: T.Tensor((num_max_tokens_per_rank, hidden), "bfloat16"),
                cum_stats: T.Tensor((E_local,), "int32"),
                num_tokens: T.int32,
                rank_idx: T.int32,
                activation_clamp: T.float32,
                rms_eps: T.float32,
                urma_channels_addr: T.int64,
                urma_rows: T.Tensor((num_ai_cores,), "int32"),
            ):
                run_stage4_kernel(
                    ws_u8, peer_offsets, in_x, in_x_sf, r_l1_x, r_l1_sf, r_l2_x, r_l2_sf, r_out,
                    sh_l2_x, sh_l2_sf, sh_out, w1_nz, w1_sf, w2_nz, w2_sf, sh_w1_nz, sh_w1_sf, sh_w2_nz, sh_w2_sf,
                    rms_weight, output, cum_stats, num_tokens, rank_idx, activation_clamp, rms_eps,
                    urma_channels_addr, urma_rows,
                )
        else:
            @T.prim_func
            def kernel(
                ws_u8: T.Tensor((WS_BYTES,), "uint8"),
                peer_offsets: T.Tensor((num_ranks,), "int64"),
                in_x: T.Tensor((num_max_tokens_per_rank, hidden), "float8_e4m3fn"),
                in_x_sf: T.Tensor((num_max_tokens_per_rank, SF_H), "uint16"),
                r_l1_x: T.Tensor((RING_ROWS, hidden), "float8_e4m3fn"),
                r_l1_sf: T.Tensor((RING_ROWS, SF_H), "uint16"),
                r_l2_x: T.Tensor((RING_ROWS, intermediate_hidden), "float8_e4m3fn"),
                r_l2_sf: T.Tensor((RING_BLKS, SF_I, BLOCK_M), "uint16"),
                r_out: T.Tensor((RING_ROWS, hidden), "bfloat16"),
                sh_l2_x: T.Tensor((PADDED_SH_ROWS, SI), "float8_e4m3fn"),
                sh_l2_sf: T.Tensor((SH_M_BLKS, SF_SI, BLOCK_M), "uint16"),
                sh_out: T.Tensor((num_max_tokens_per_rank, hidden), "bfloat16"),
                w1_nz: T.Tensor((E_local * N1_BLKS, BLOCK_N, hidden // 2), "int8"),
                w1_sf: T.Tensor((E_local * N1_BLKS, SF_H, BLOCK_N), "uint16"),
                w2_nz: T.Tensor((E_local * N2_BLKS, BLOCK_N, intermediate_hidden // 2), "int8"),
                w2_sf: T.Tensor((E_local * N2_BLKS, SF_I, BLOCK_N), "uint16"),
                sh_w1_nz: T.Tensor((SH_N1_BLKS, BLOCK_N, hidden), "float8_e4m3fn"),
                sh_w1_sf: T.Tensor((SH_N1_BLKS, SF_H, BLOCK_N), "uint16"),
                sh_w2_nz: T.Tensor((N2_BLKS, BLOCK_N, SI), "float8_e4m3fn"),
                sh_w2_sf: T.Tensor((N2_BLKS, SF_SI, BLOCK_N), "uint16"),
                rms_weight: T.Tensor((hidden,), "bfloat16"),
                output: T.Tensor((num_max_tokens_per_rank, hidden), "bfloat16"),
                cum_stats: T.Tensor((E_local,), "int32"),
                num_tokens: T.int32,
                rank_idx: T.int32,
                activation_clamp: T.float32,
                rms_eps: T.float32,
            ):
                run_stage4_kernel(
                    ws_u8, peer_offsets, in_x, in_x_sf, r_l1_x, r_l1_sf, r_l2_x, r_l2_sf, r_out,
                    sh_l2_x, sh_l2_sf, sh_out, w1_nz, w1_sf, w2_nz, w2_sf, sh_w1_nz, sh_w1_sf, sh_w2_nz, sh_w2_sf,
                    rms_weight, output, cum_stats, num_tokens, rank_idx, activation_clamp, rms_eps,
                    T.int64(0), cum_stats,
                )

        return kernel

    raw_kernel = _jit_factory()
    return _Stage4KernelWrapper(
        raw_kernel,
        ws_layout,
        soft_clamp=bool(soft_clamp),
        combine_urma=bool(combine_urma),
        use_sentinel=bool(use_sentinel),
    ), ws_layout


class _Stage4KernelWrapper:
    """Transparent host-side safety wrapper around the compiled Stage 4 TileLang JIT kernel.

    Enforces O(1) zero-sync host invariants (R-02/R-03/R-08) while forwarding all attribute access
    (e.g., `get_kernel_source()`) to the underlying compiled kernel.
    """

    def __init__(
        self,
        kernel,
        ws_layout: Stage4WorkspaceLayout,
        *,
        soft_clamp: bool,
        combine_urma: bool,
        use_sentinel: bool,
    ):
        self._kernel = kernel
        self._ws_layout = ws_layout
        self._cap = int(ws_layout.num_max_tokens_per_rank)
        self._soft_clamp = soft_clamp
        self._combine_urma = combine_urma
        self._expected_sig = ws_layout.layout_signature(use_sentinel)
        self._jetty_cache_start = ws_layout.off_urma_jetty_cache
        self._jetty_cache_end = ws_layout.off_urma_jetty_cache + ws_layout.num_ai_cores * K_JETTY_CACHE_BYTES_PER_CORE

    def __getattr__(self, name: str):
        return getattr(self._kernel, name)

    def __call__(self, *args, **kwargs):
        n_args = len(args)
        ws_u8 = args[0] if n_args > 0 else kwargs.get("ws_u8")
        num_tokens = args[23] if n_args > 23 else kwargs.get("num_tokens")

        # R-02: Prevent out-of-bounds workspace writes when dynamic batch exceeds compiled capacity.
        if num_tokens is not None:
            nt = int(num_tokens)
            if nt < 0 or nt > self._cap:
                raise ValueError(
                    f"Stage4 Mega-MoE num_tokens={nt} out of valid range [0, {self._cap}] "
                    f"(num_max_tokens_per_rank={self._cap})."
                )

        # R-03: Reject non-finite or non-positive activation_clamp under soft_clamp=True (prevents 100% NaN).
        if self._soft_clamp:
            activation_clamp = args[25] if n_args > 25 else kwargs.get("activation_clamp")
            if activation_clamp is not None:
                cval = float(activation_clamp)
                if (not math.isfinite(cval)) or cval <= 0.0:
                    raise ValueError(
                        f"Stage4 Mega-MoE soft_clamp=True requires finite positive activation_clamp, got {activation_clamp!r}."
                    )

        # R-08a/R-08b: Detect mismatched Stage4WorkspaceLayout or recreated/destroyed UrmaChannelManager.
        if ws_u8 is not None:
            data_ptr_fn = getattr(ws_u8, "data_ptr", None)
            if data_ptr_fn is not None:
                ws_ptr = int(data_ptr_fn())
                reg_sig = _WS_INIT_REGISTRY.get(ws_ptr)
                if reg_sig is not None and reg_sig != self._expected_sig:
                    raise RuntimeError(
                        "Stage4 Mega-MoE workspace layout mismatch: ws_u8 was initialized for a different "
                        "Stage4WorkspaceLayout (e.g. different cap/E/dispatch_urma/use_sentinel). "
                        "Call ws_layout.init_workspace(ws_u8, use_sentinel=...) before launching this kernel."
                    )

                if self._combine_urma:
                    urma_addr = args[27] if n_args > 27 else kwargs.get("urma_channels_addr")
                    if urma_addr is not None:
                        addr_i = int(urma_addr)
                        cur_gen = _URMA_ADDR_GEN.get(addr_i)
                        if cur_gen == -1:
                            raise RuntimeError(
                                "Stage4 Mega-MoE launched with a destroyed UrmaChannelManager (urma_channels_addr invalidated)."
                            )
                        if cur_gen is not None:
                            key = (ws_ptr, addr_i)
                            prev_gen = _WS_URMA_LAST_GEN.get(key)
                            if prev_gen is not None and prev_gen != cur_gen:
                                ws_u8[self._jetty_cache_start : self._jetty_cache_end].zero_()
                            _WS_URMA_LAST_GEN[key] = cur_gen

        return self._kernel(*args, **kwargs)
