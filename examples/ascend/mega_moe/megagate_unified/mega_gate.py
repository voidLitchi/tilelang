"""Public GLM MegaGate entry point.

The implementation is split into independent Decode, Prefill, and physical
map modules so each device path can be compiled and benchmarked separately.
Decode and Prefill are separate launch paths. The tuned boundary remains ``T <= 128`` for Decode and ``T > 128`` for Prefill.
"""

import math
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))

try:
    from ._mega_gate_decode import H, E, K, CORES, MAX_TOKENS, _decode_kernel
    from ._mega_gate_prefill import _prefill_kernel, _plan
    from ._mega_gate_physical_map import _physical_map_kernel
except ImportError:
    from _mega_gate_decode import H, E, K, CORES, MAX_TOKENS, _decode_kernel
    from _mega_gate_prefill import _prefill_kernel, _plan
    from _mega_gate_physical_map import _physical_map_kernel

__all__ = ["bf16_mega_gate"]

CORE_COUNT_32 = 32
CORE_COUNT_36 = 36
CORE_MODE_NATIVE32 = "native32"
CORE_MODE_TARGET36_SIM32 = "target36_sim32"
CORE_MODE_NATIVE36 = "native36"


def _resolve_core_mode(core_mode):
    """Return ``(target_cores, active_cores, normalized_mode)``.

    ``target36_sim32`` keeps the 36-core target metadata while using the
    validated 32-core schedule.  ``native36`` enables 36 active blocks for a
    36-core device.  Decode keeps its existing 32-core layout in both modes.
    """
    mode = core_mode or os.environ.get("MEGAGATE_CORE_MODE", CORE_MODE_NATIVE32)
    aliases = {"32": CORE_MODE_NATIVE32, "36": CORE_MODE_NATIVE36, "36_sim32": CORE_MODE_TARGET36_SIM32}
    mode = aliases.get(mode, mode)
    if mode == CORE_MODE_NATIVE32:
        return CORE_COUNT_32, CORE_COUNT_32, mode
    if mode == CORE_MODE_TARGET36_SIM32:
        return CORE_COUNT_36, CORE_COUNT_32, mode
    if mode == CORE_MODE_NATIVE36:
        return CORE_COUNT_36, CORE_COUNT_36, mode
    raise ValueError(
        "core_mode must be 'native32', 'target36_sim32', or 'native36'"
    )


def bf16_mega_gate(
    x,
    weight,
    num_topk=8,
    use_shared_as_routed=False,
    num_shared_experts=0,
    routed_scaling_factor=2.5,
    ep_rank=0,
    scoring_func="sigmoid",
    *,
    bias=None,
    mask=None,
    out=None,
    ids_dtype="int32",
    round_logits_to_bf16=False,
    to_physical_map=None,
    logical_count=None,
    unmapped_topk_idx=None,
    core_mode=None,
):
    """Route tokens to eight experts and return IDs and normalized weights.

    Args:
        x: Contiguous BF16 activations with shape ``[T, 7168]`` on an NPU.
        weight: Contiguous BF16 expert gate with shape ``[576, 7168]``.
        num_topk: Must be 8 for the GLM router.
        use_shared_as_routed: Shared-expert routing is unsupported and must be
            false.
        num_shared_experts: Retained for API compatibility. It is not used by
            this local Top-8 router.
        routed_scaling_factor: Finite FP32 scale applied after Top-8
            normalization.
        ep_rank: Rank offset used by physical-replica selection. It is ignored
            when no physical map is supplied.
        scoring_func: Must be ``"sigmoid"``.
        bias: Optional contiguous FP32 ``[576]`` ranking correction. It does
            not change the normalized output weights.
        mask: Optional contiguous boolean ``[T]`` mask. False rows produce
            expert IDs of -1 and zero weights.
        out: Optional ``(ids, weights)`` output tensors for buffer reuse.
        ids_dtype: ``"int32"`` or ``"int64"``.
        round_logits_to_bf16: Legacy option. This implementation always keeps
            logits in FP32, so true is rejected.
        to_physical_map: Optional contiguous int32 ``[576, D]`` map. The
            first ``logical_count[e]`` entries in row ``e`` are physical IDs
            for logical expert ``e``. Active entries should be globally unique
            so downstream dispatch keeps replica queues separate. A token
            selects one replica by its token index and ``ep_rank``. Both map
            arguments must be supplied together.
        logical_count: Optional contiguous int32 ``[576]`` number of valid
            physical replicas for each logical expert. Values must be in
            ``[1, D]``.
        unmapped_topk_idx: Optional output buffer with shape ``[T, 8]`` and
            ``ids_dtype``. When supplied, it receives the logical IDs before
            ``ids`` is replaced by physical IDs.
        core_mode: ``native32`` by default. ``target36_sim32`` selects the
            36-core target while executing the validated 32-core schedule.
            ``native36`` launches 36 active blocks and requires a 36-core NPU.

    Returns:
        A pair ``(ids, weights)`` with shapes ``[T, 8]``. IDs use
        ``ids_dtype`` and weights are FP32. With a physical map, ``ids`` holds
        physical IDs and ``unmapped_topk_idx`` can retain logical IDs.
        ``T=0`` returns empty tensors.

    The implementation supports ``0 <= T <= 2**20``. Decode uses the compact
    kernel through 128 rows. Prefill uses the dynamic tiled kernel beyond that
    tuned boundary.
    """
    if round_logits_to_bf16:
        raise ValueError("This MegaGate keeps FP32 logits. Omit round_logits_to_bf16 or pass False.")
    if num_topk != K or use_shared_as_routed:
        raise ValueError("expected GLM Top-8 with no shared routing")
    if scoring_func != "sigmoid" or ids_dtype not in ("int32", "int64"):
        raise ValueError("expected sigmoid and int32 or int64 IDs")
    _target_cores, active_cores, _ = _resolve_core_mode(core_mode)
    id_type = torch.int64 if ids_dtype == "int64" else torch.int32
    if x.device.type != "npu" or x.ndim != 2 or not math.isfinite(routed_scaling_factor):
        raise ValueError("expected 2D NPU input and finite scale")
    t = x.shape[0]
    if t > MAX_TOKENS:
        raise ValueError("too many tokens")

    def check(tensor, shape, dtype):
        if tensor.device != x.device or tensor.dtype != dtype or tensor.shape != shape or not tensor.is_contiguous():
            raise ValueError(f"expected contiguous {dtype} {shape} on {x.device}")

    check(x, (t, H), torch.bfloat16)
    check(weight, (E, H), torch.bfloat16)
    if bias is not None:
        check(bias, (E,), torch.float32)
    if mask is not None:
        check(mask, (t,), torch.bool)
    if (to_physical_map is None) != (logical_count is None):
        raise ValueError("to_physical_map and logical_count must be supplied together")
    if to_physical_map is not None:
        if not isinstance(ep_rank, int) or not 0 <= ep_rank < (1 << 31):
            raise ValueError("ep_rank must be an integer in [0, 2**31)")
        if (
            to_physical_map.device != x.device
            or to_physical_map.dtype != torch.int32
            or to_physical_map.ndim != 2
            or to_physical_map.shape[0] != E
            or to_physical_map.shape[1] <= 0
            or not to_physical_map.is_contiguous()
        ):
            raise ValueError(f"expected contiguous int32 [{E}, D] physical map on {x.device}")
        check(logical_count, (E,), torch.int32)
    if out is None:
        out = (x.new_empty((t, K), dtype=id_type), x.new_empty((t, K), dtype=torch.float32))
    ids, weights = out
    check(ids, (t, K), id_type)
    check(weights, (t, K), torch.float32)
    if unmapped_topk_idx is not None:
        check(unmapped_topk_idx, (t, K), id_type)
        if t and unmapped_topk_idx.data_ptr() == ids.data_ptr():
            raise ValueError("unmapped_topk_idx must use a separate output buffer")
    if t:
        with torch.npu.device(x.device):
            opts = (bias is not None, mask is not None, ids_dtype == "int64")
            if t <= 128:
                _, launch = _decode_kernel(*opts)
                rows = (t + 15) // 16 * 16
                scratch = x.new_empty((rows, CORES * 192), dtype=torch.float32)
            else:
                _, launch = _prefill_kernel(*opts, active_cores)
                bm, _, parts = _plan(t)
                tiles = min(active_cores, (t + bm - 1) // bm)
                scratch = x.new_empty((tiles * bm * parts // 4, 4 * E), dtype=torch.float32)
            launch(x, weight, bias, mask, ids, weights, float(routed_scaling_factor), scratch)
    # Keep the main Cube/Vector kernel cache unchanged. Mapping is an optional
    # SIMT VF post-pass, so calls without replicas retain the original path.
    if to_physical_map is not None and t:
        with torch.npu.device(x.device):
            if unmapped_topk_idx is not None:
                unmapped_topk_idx.copy_(ids)
            _, map_launch = _physical_map_kernel(
                ids_dtype == "int64", to_physical_map.shape[1], active_cores
            )
            map_launch(ids, to_physical_map, logical_count, int(ep_rank))
    elif unmapped_topk_idx is not None:
        with torch.npu.device(x.device):
            unmapped_topk_idx.copy_(ids)
    return ids, weights
