"""TileLang Ascend 950 (dav-3510) Lightning Indexer Sparse Backward entrypoint.

Provides two standalone, optimal-configuration target kernels for DeepSeek-V4.1-Flash
(static ``H=32, D=128, K=512, BK=128``, dynamic ``B, S_q, S_k``, runtime ``scale``,
multi-SKU ``num_cores`` in ``{28, 32, 36}``):

- ``variant="v7"`` (default, :mod:`.kernel_v7`): Pure-AIV 5-stage pipeline with fused
  256B SIMD pair-sort/contiguity analyzer and packed-``uint64`` 8-pair strided DMA.
  Fastest and cleanest on window-dominated, partial-valid, and all-``-1`` workloads.
- ``variant="v9_coop"`` (:mod:`.kernel_v9_coop`): 3-way cooperative gather
  (``32 AIC + 48 AIV0 + 48 AIV1``) with AIC DCache preload and pure-MTE2 AIV gather.
  Improves mixed-span and scattered/random workloads while preserving full accuracy.

Both variants share pure-SIMD TileLang auxiliary kernels (``zero_fp32`` with L2
pre-warming ``NORMAL_FV``, and ``cast_fp32_to_bf16`` with streaming L2 policies) to
avoid any dependency on aclnn OPP kernels.
"""

from functools import lru_cache
from typing import Optional, Tuple

import torch
import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from .kernel_v7 import build_lightning_indexer_bwd_v7_kernel
from .kernel_v9_coop import build_lightning_indexer_bwd_v9_coop_kernel

SUPPORTED_NUM_CORES = (28, 32, 36)
SUPPORTED_VARIANTS = ("v7", "v9_coop")


def build_lightning_indexer_sparse_bwd_kernel(
    H: int = 32,
    D: int = 128,
    K: int = 512,
    *,
    num_cores: int = 32,
    variant: str = "v7",
):
    """Build the TileLang Ascend PrimFunc for the selected target variant.

    Parameters
    ----------
    H, D, K : int
        Static DeepSeek-V4.1-Flash dimensions (``H=32, D=128, K=512``).
    num_cores : int
        Persistent AI Core grid size (``28``, ``32`` [default], or ``36``).
    variant : {"v7", "v9_coop"}
        Target kernel implementation: ``"v7"`` (pure-AIV 5-stage, default) or
        ``"v9_coop"`` (3-way ``32+48+48`` AIC+2xAIV cooperative gather).
    """
    if variant == "v7":
        return build_lightning_indexer_bwd_v7_kernel(H=H, D=D, K=K, num_cores=num_cores)
    if variant == "v9_coop":
        return build_lightning_indexer_bwd_v9_coop_kernel(H=H, D=D, K=K, num_cores=num_cores)
    raise ValueError(f"Unsupported variant={variant!r}; expected one of {SUPPORTED_VARIANTS}")


def build_zero_fp32_kernel(D: int = 128, *, num_cores: int = 32, tile_rows: int = 64):
    """Pure-SIMD TileLang zeroing kernel for ``dk_fp32 [N_k, D]`` with L2 pre-warming."""
    N_k = T.dynamic("N_k")
    num_aiv = num_cores * 2
    assert D == 128

    @T.prim_func
    def zero_fp32(buf: T.Tensor((N_k, D), "float32")):
        with T.Kernel(num_aiv) as bx:
            ub = T.alloc_shared((tile_rows, D), "float32")
            with T.SimdVF():
                full32 = S.pset(32, "PAT_ALL")
                z = S.vdup(T.float32(0.0), "float32", full32)
                for r in range(tile_rows):
                    S.vsts(ub[r, 0], z, full32, "NORM_B32")
                    S.vsts(ub[r, 64], z, full32, "NORM_B32")

            rows_per_core = N_k // num_aiv
            rem = N_k % num_aiv
            r_start = bx * rows_per_core + T.min(bx, rem)
            r_count = rows_per_core + T.if_then_else(bx < rem, 1, 0)
            n_chunks = T.ceildiv(r_count, tile_rows)
            for c in T.serial(n_chunks):
                off = r_start + c * tile_rows
                valid = T.min(tile_rows, r_start + r_count - off)
                # NORMAL_FV pre-allocates dk_fp32 into the 128 MB L2 cache before atomic scatter.
                T.copy(ub[0:valid, 0:D], buf[off : off + valid, 0:D], l2_cache_ctrl="NORMAL_FV")

    return zero_fp32


def build_cast_fp32_to_bf16_kernel(D: int = 128, *, num_cores: int = 32, tile_rows: int = 64):
    """Pure-SIMD TileLang FP32->BF16 cast kernel for ``dk_fp32 -> dk_bf16``."""
    N_k = T.dynamic("N_k")
    num_aiv = num_cores * 2
    assert D == 128

    @T.prim_func
    def cast_fp32_to_bf16(
        src: T.Tensor((N_k, D), "float32"),
        dst: T.Tensor((N_k, D), "bfloat16"),
    ):
        with T.Kernel(num_aiv) as bx:
            src_ub = T.alloc_shared((tile_rows, D), "float32")
            dst_ub = T.alloc_shared((tile_rows, D), "bfloat16")

            rows_per_core = N_k // num_aiv
            rem = N_k % num_aiv
            r_start = bx * rows_per_core + T.min(bx, rem)
            r_count = rows_per_core + T.if_then_else(bx < rem, 1, 0)
            n_chunks = T.ceildiv(r_count, tile_rows)

            for c in T.Pipelined(n_chunks, num_stages=2):
                off = r_start + c * tile_rows
                valid = T.min(tile_rows, r_start + r_count - off)
                T.copy(src[off : off + valid, 0:D], src_ub[0:valid, 0:D], l2_cache_ctrl="NOTALLOC_DROP")
                with T.SimdVF():
                    full32 = S.pset(32, "PAT_ALL")
                    full16 = S.pset(16, "PAT_ALL")
                    for r in range(tile_rows):
                        e, o = S.vld2(src_ub[r, 0], "DINTLV_B32")
                        bf_e = S.vcvt(e, "bfloat16", full32, sat=False, part=0)
                        bf_o = S.vcvt(o, "bfloat16", full32, sat=False, part=1)
                        merged = S.vor(
                            T.reinterpret(bf_e, "uint16x128"),
                            T.reinterpret(bf_o, "uint16x128"),
                            full16,
                        )
                        S.vsts(dst_ub[r, 0], T.reinterpret(merged, "bfloat16x128"), full16, "NORM_B16")
                T.copy(dst_ub[0:valid, 0:D], dst[off : off + valid, 0:D], l2_cache_ctrl="NOTALLOC_CI")

    return cast_fp32_to_bf16


_COMPILE_COUNT = 0


def get_compile_count() -> int:
    """Return how many times the cached main kernel builder has compiled a kernel."""
    return _COMPILE_COUNT


def reset_compile_cache() -> None:
    """Clear all compiled kernel caches and reset the compile counter."""
    global _COMPILE_COUNT
    _get_compiled_kernel.cache_clear()
    _get_compiled_zero_kernel.cache_clear()
    _get_compiled_cast_kernel.cache_clear()
    _COMPILE_COUNT = 0


@lru_cache(maxsize=16)
def _get_compiled_kernel(H: int, D: int, K: int, num_cores: int, variant: str):
    global _COMPILE_COUNT
    _COMPILE_COUNT += 1
    prim_func = build_lightning_indexer_sparse_bwd_kernel(
        H=H,
        D=D,
        K=K,
        num_cores=num_cores,
        variant=variant,
    )
    return tilelang.compile(prim_func, target="ascend", out_idx=[])


@lru_cache(maxsize=8)
def _get_compiled_zero_kernel(D: int, num_cores: int):
    return tilelang.compile(build_zero_fp32_kernel(D=D, num_cores=num_cores), target="ascend", out_idx=[])


@lru_cache(maxsize=8)
def _get_compiled_cast_kernel(D: int, num_cores: int):
    return tilelang.compile(build_cast_fp32_to_bf16_kernel(D=D, num_cores=num_cores), target="ascend", out_idx=[])


def lightning_indexer_sparse_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    indices: torch.Tensor,
    dI: torch.Tensor,
    scale: float = 1.0,
    dk_workspace: Optional[torch.Tensor] = None,
    *,
    accumulate_dk: bool = False,
    num_cores: int = 32,
    variant: str = "v7",
    use_tilelang_aux: bool = True,
    dq_out: Optional[torch.Tensor] = None,
    dk_out: Optional[torch.Tensor] = None,
    dw_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1-Flash Sparse Lightning Indexer Backward on Ascend 950.

    Args:
        q: ``[B, S_q, H, D]``, ``bfloat16``, contiguous (v1 static ``H=32, D=128``).
        k: ``[B, S_k, D]``, ``bfloat16``, contiguous.
        w: ``[B, S_q, H]``, ``float32``, contiguous.
        indices: ``[B, S_q, K]``, ``int32``, contiguous (v1 static ``K=512``, values in ``[0, S_k)`` or ``-1``).
        dI: ``[B, S_q, K]``, ``float32``, contiguous (v1 static ``K=512``).
        scale: Optional dot-product scale ``alpha`` (default ``1.0``).
        dk_workspace: Optional ``[B, S_k, D]`` ``float32`` workspace buffer for atomic ``dK`` accumulation.
        accumulate_dk: If ``True`` and ``dk_workspace`` is provided, accumulate into ``dk_workspace``
            without zeroing it first (supports cross-layer ``dK`` accumulation).
        num_cores: Persistent AI Core count (``28``, ``32`` [default], or ``36``).
        variant: Target kernel variant (``"v7"`` pure-AIV or ``"v9_coop"`` 3-way ``32+48+48``).
        use_tilelang_aux: Use pure-SIMD TileLang kernels to zero ``dk_workspace`` and cast ``dk_fp32 -> bf16``.
        dq_out / dk_out / dw_out: Optional pre-allocated output tensors.

    Returns:
        ``(dq, dk, dw)`` with shapes ``[B, S_q, H, D]`` (``bf16``), ``[B, S_k, D]`` (``bf16``),
        and ``[B, S_q, H]`` (``fp32``).
    """
    if q.ndim != 4:
        raise ValueError(f"Expected q to be 4D [B, S_q, H, D], got {tuple(q.shape)}")
    B, S_q, H, D = q.shape
    if k.ndim != 3 or k.shape[0] != B or k.shape[2] != D:
        raise ValueError(f"Expected k shape [B={B}, S_k, D={D}], got {tuple(k.shape)}")
    S_k = k.shape[1]
    if w.shape != (B, S_q, H):
        raise ValueError(f"Expected w shape {(B, S_q, H)}, got {tuple(w.shape)}")
    if indices.ndim != 3 or indices.shape[:2] != (B, S_q):
        raise ValueError(f"Expected indices shape [B={B}, S_q={S_q}, K], got {tuple(indices.shape)}")
    K_dim = indices.shape[2]
    if dI.shape != (B, S_q, K_dim):
        raise ValueError(f"Expected dI shape {(B, S_q, K_dim)}, got {tuple(dI.shape)}")

    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise TypeError(f"v1 requires q/k bfloat16, got q={q.dtype}, k={k.dtype}")
    if w.dtype != torch.float32 or dI.dtype != torch.float32:
        raise TypeError(f"v1 requires w/dI float32, got w={w.dtype}, dI={dI.dtype}")
    if indices.dtype != torch.int32:
        raise TypeError(f"v1 requires indices int32, got {indices.dtype}")

    q = q.contiguous()
    k = k.contiguous()
    w = w.contiguous()
    indices = indices.contiguous()
    dI = dI.contiguous()

    N_q = B * S_q
    N_k = B * S_k

    if dq_out is None:
        dq = torch.empty((B, S_q, H, D), dtype=torch.bfloat16, device=q.device)
    else:
        assert dq_out.shape == (B, S_q, H, D) and dq_out.dtype == torch.bfloat16 and dq_out.is_contiguous()
        dq = dq_out

    if dw_out is None:
        dw = torch.empty((B, S_q, H), dtype=torch.float32, device=q.device)
    else:
        assert dw_out.shape == (B, S_q, H) and dw_out.dtype == torch.float32 and dw_out.is_contiguous()
        dw = dw_out

    if dk_workspace is None:
        if accumulate_dk:
            raise ValueError("accumulate_dk=True requires an explicit dk_workspace tensor")
        dk_fp32 = torch.empty((B, S_k, D), dtype=torch.float32, device=q.device)
        need_zero = True
    else:
        if dk_workspace.shape != (B, S_k, D) or dk_workspace.dtype != torch.float32 or not dk_workspace.is_contiguous():
            raise ValueError(
                f"dk_workspace must be contiguous float32 with shape {(B, S_k, D)}, "
                f"got shape={tuple(dk_workspace.shape)}, dtype={dk_workspace.dtype}, "
                f"contiguous={dk_workspace.is_contiguous()}"
            )
        dk_fp32 = dk_workspace
        need_zero = not accumulate_dk

    if need_zero:
        if use_tilelang_aux:
            _get_compiled_zero_kernel(D, num_cores)(dk_fp32.view(N_k, D))
        else:
            dk_fp32.zero_()

    kernel = _get_compiled_kernel(H, D, K_dim, num_cores, variant)
    kernel(
        q.view(N_q, H, D),
        k.view(N_k, D),
        w.view(N_q, H),
        indices.view(N_q, K_dim),
        dI.view(N_q, K_dim),
        dq.view(N_q, H, D),
        dk_fp32.view(N_k, D),
        dw.view(N_q, H),
        int(S_q),
        int(S_k),
        float(scale),
    )

    if use_tilelang_aux:
        if dk_out is None:
            dk = torch.empty((B, S_k, D), dtype=torch.bfloat16, device=q.device)
        else:
            assert dk_out.shape == (B, S_k, D) and dk_out.dtype == torch.bfloat16 and dk_out.is_contiguous()
            dk = dk_out
        _get_compiled_cast_kernel(D, num_cores)(dk_fp32.view(N_k, D), dk.view(N_k, D))
    else:
        dk = dk_fp32.to(torch.bfloat16)
        if dk_out is not None:
            dk_out.copy_(dk)
            dk = dk_out

    return dq, dk, dw
