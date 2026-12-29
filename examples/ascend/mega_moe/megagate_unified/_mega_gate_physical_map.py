"""Physical logical-to-replica ID mapping kernel."""

from functools import lru_cache

import tilelang
import torch_npu  # noqa: F401
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange

try:
    from ._mega_gate_decode import E, K, CORES, REPLICA_HASH
except ImportError:
    from _mega_gate_decode import E, K, CORES, REPLICA_HASH

@lru_cache(maxsize=32)
def _physical_map_kernel(wide, replicas, core_count=CORES):
    """Build the SIMT VF post-pass that maps logical IDs to physical IDs."""
    t = T.dynamic("live_rows")
    id_type = "int64" if wide else "int32"
    groups = (t + 3) // 4

    @T.prim_func
    def mega_gate_physical_map(
        ids: T.Tensor((t, K), id_type),
        mapping: T.Tensor((E, replicas), "int32"),
        counts: T.Tensor((E,), "int32"),
        rank: T.int32,
    ):
        with T.Kernel(core_count) as block, T.SimtVF(threads=32):
            thread = T.get_thread_binding()
            row_in_group = thread // K
            slot = thread % K
            for group in T.serial(block, groups, core_count):
                row = group * 4 + row_in_group
                if row < t:
                    logical = ids[row, slot]
                    if logical >= 0:
                        copies = counts[logical]
                        T.device_assert(0 < copies and copies <= replicas,
                                        msg="invalid physical replica count")
                        if 0 < copies and copies <= replicas:
                            choice = (T.cast(row, T.int64) * REPLICA_HASH +
                                      T.cast(rank, T.int64)) % T.cast(copies, T.int64)
                            mapped = mapping[T.cast(logical, T.int64), T.cast(choice, T.int32)]
                            ids[row, slot] = T.cast(mapped, T.int64) if wide else mapped

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    }
    if hasattr(tilelang.PassConfigKey, "TL_ENABLE_ASCEND_REPLICATE_ARGS"):
        pass_configs[tilelang.PassConfigKey.TL_ENABLE_ASCEND_REPLICATE_ARGS] = True
    compiled = tilelang.compile(
        mega_gate_physical_map, target="ascend", execution_backend="tvm_ffi", out_idx=[],
        pass_configs=pass_configs,
    )
    install_torch_npu_stream_exchange()
    executable = compiled.adapter.get_exportable_executable()
    if isinstance(executable, tvm.runtime.Executable):
        executable = executable.jit()
    launch = compiled.execution_backend_spec.wrap_callable(executable.main, compiled.prim_func)
    return compiled, launch


