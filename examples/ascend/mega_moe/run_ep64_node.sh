#!/usr/bin/env bash
# Single-node entrypoint for 8-node (64-card EP64) TileLang Stage 4 Mega-MoE benchmark.
# Designed to run directly inside an existing multi-node SGLang Ascend 950 Docker container.
#
# Quick usage inside the SGLang container:
#   1) 10s preflight check on Node 0 (no NPU contention):
#        bash examples/ascend/mega_moe/run_ep64_node.sh --check
#   2) Run on all 8 nodes (only NODE_RANK=0..7 differs):
#        NODE_RANK=0 MASTER_ADDR=<node0_ip> bash examples/ascend/mega_moe/run_ep64_node.sh
#
# Optional env vars (auto-detected / safe defaults if omitted):
#   NNODES=8  LOCAL_WORLD_SIZE=8  MASTER_PORT=29861
#   OUT_DIR=<dir>                 (default: ./ep64_out)
#   TILELANG_CACHE_DIR=<dir>      (default: /tmp/tl_ep64_cache)
#   EXTRA_ARGS="--no-t192"        (forwarded to bench_ep64_stage4.py)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

MODE="run"
IS_FULL_SPEC="0"
IS_IMB_SWEEP="0"
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)           MODE="check"; shift ;;
    --precompile)      MODE="precompile"; shift ;;
    --full-spec)       IS_FULL_SPEC="1"; PASSTHROUGH+=("$1"); shift ;;
    --imbalance-sweep) IS_IMB_SWEEP="1"; PASSTHROUGH+=("$1"); shift ;;
    *)                 PASSTHROUGH+=("$1"); shift ;;
  esac
done
if [[ " ${EXTRA_ARGS:-} " == *" --full-spec "* ]]; then
  IS_FULL_SPEC="1"
fi
if [[ " ${EXTRA_ARGS:-} " == *" --imbalance-sweep "* ]]; then
  IS_IMB_SWEEP="1"
fi

# 1. Auto-source CANN if ASCEND_HOME_PATH is not already configured in the SGLang container
if [[ -z "${ASCEND_HOME_PATH:-}" ]] || [[ ! -x "${ASCEND_HOME_PATH}/bin/bisheng" ]]; then
  for cand in \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/cann-9.3.0/set_env.sh \
    /usr/local/Ascend/cann-9.3.0-beta.1/set_env.sh \
    /usr/local/Ascend/cann/set_env.sh; do
    if [[ -f "${cand}" ]]; then
      set +u
      # shellcheck disable=SC1090
      source "${cand}"
      set -u
      break
    fi
  done
fi

# 2. Configure PYTHONPATH: prefer local repo build if present, else reuse container's tilelang
#    Optional: set DEEP_GEMM_PATH=/path/to/DeepGEMM-Ascend-urma to benchmark against a URMA-enabled DeepGEMM build.
_EXTRA_PY="${DEEP_GEMM_PATH:+${DEEP_GEMM_PATH}:}"
if [[ -d "${REPO_ROOT}/build/lib" ]]; then
  mkdir -p "${REPO_ROOT}/build/tvm"
  export PYTHONPATH="${_EXTRA_PY}${REPO_ROOT}:${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
else
  export PYTHONPATH="${_EXTRA_PY}${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
fi

# 3. Runtime & HCCL safety defaults (never overwrite existing SGLang container settings)
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-ERROR}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/tl_ep64_cache}"
mkdir -p "${TILELANG_CACHE_DIR}"

# 4. Auto-probe GCC 11/13 header compatibility for bisheng (Ubuntu 24 containers with GCC 13)
if [[ -z "${CPLUS_INCLUDE_PATH:-}" ]] && [[ -d /usr/include/c++/11 ]] && command -v bisheng >/dev/null 2>&1; then
  _probe_src="/tmp/tl_bisheng_probe_$$.cpp"
  _probe_obj="/tmp/tl_bisheng_probe_$$.o"
  printf '#include <type_traits>\nint f() { return std::is_same_v<int,int>; }\n' > "${_probe_src}"
  if ! bisheng -std=c++20 -c "${_probe_src}" -o "${_probe_obj}" >/dev/null 2>&1; then
    export CPLUS_INCLUDE_PATH="/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11"
  fi
  rm -f "${_probe_src}" "${_probe_obj}"
fi

# 5. Preflight check mode (safe, CPU-only, zero NPU lock)
if [[ "${MODE}" == "check" ]]; then
  echo "=== [EP64 PREFLIGHT CHECK] host=$(hostname) ==="
  echo "  REPO_ROOT          = ${REPO_ROOT}"
  echo "  ASCEND_HOME_PATH   = ${ASCEND_HOME_PATH:-<unset>}"
  echo "  bisheng            = $(command -v bisheng || echo MISSING)"
  echo "  g++                = $(command -v g++ || echo MISSING)"
  echo "  CPLUS_INCLUDE_PATH = ${CPLUS_INCLUDE_PATH:-<default>}"
  echo "  TILELANG_CACHE_DIR = ${TILELANG_CACHE_DIR}"
  echo "  HCCL_SOCKET_IFNAME = ${HCCL_SOCKET_IFNAME:-<auto>}"
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 - <<'PY'
import os, sys
def check(mod):
    try:
        m = __import__(mod)
        print(f"  [OK]   import {mod:<12s} -> {getattr(m, '__file__', 'builtin')}")
        return m
    except Exception as e:
        print(f"  [FAIL] import {mod:<12s} -> {e}")
        return None

torch = check("torch")
check("torch_npu")
dg = check("deep_gemm")
if dg is not None:
    import inspect
    has_symm = hasattr(dg, "SymmBuffer") and hasattr(dg, "_C")
    has_mm = hasattr(dg, "fp8_fp4_mega_moe")
    has_urma = False
    if has_mm:
        try:
            ps = inspect.signature(dg.fp8_fp4_mega_moe).parameters
            has_urma = any(k in ps for k in ("combine_urma", "use_urma", "enable_urma", "urma", "combine_mode"))
        except Exception:
            pass
    try:
        import deep_gemm.testing  # noqa: F401
        has_test = True
    except ImportError:
        has_test = False
    print(f"         deep_gemm SymmBuffer={has_symm} fp8_fp4_mega_moe={has_mm} AscendC_URMA={has_urma} testing/msprof={has_test}")
    if not has_urma:
        print("         [NOTE] Container deep_gemm is MTE-only; set DEEP_GEMM_PATH=<urma-build> for live URMA AscendC comparison (else auto-compares vs B09 URMA ref 220.83us).")
tl = check("tilelang")
if tl is None:
    print("\n[ACTION NEEDED] `tilelang` is not installed/built yet in this container.")
    print("  Build inside this container (once, on shared dir or each node):")
    print("    mkdir -p build && cd build && cmake .. -DUSE_ASCEND=ON && make -j$(nproc)")
    sys.exit(2)
try:
    import tilelang_mega_moe_stage4 as s4
    s4.ensure_urma_lib()
    print(f"  [OK]   URMA helper compiled/loaded -> {s4.TL_URMA_SO_PATH}")
except Exception as e:
    print(f"  [FAIL] URMA helper build -> {e}")
    sys.exit(3)
print("\n=== PREFLIGHT PASSED: Ready for 8-node EP64 benchmark! ===")
PY
  exit 0
fi

NNODES="${NNODES:-8}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-29861}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/ep64_out}"
mkdir -p "${OUT_DIR}"

if [[ "${MODE}" == "precompile" ]]; then
  echo "=== [EP64 PRECOMPILE] Offline CPU compile of all EP64 kernels (zero NPU) -> ${TILELANG_CACHE_DIR} ==="
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -u "${SCRIPT_DIR}/bench_ep64_stage4.py" \
    --num-nodes "${NNODES}" \
    --local-world-size "${LOCAL_WORLD_SIZE}" \
    --precompile-only \
    "${PASSTHROUGH[@]}"
  exit 0
fi

if [[ -z "${MASTER_ADDR}" ]]; then
  echo "[ERROR] MASTER_ADDR is required! Example:"
  echo "  NODE_RANK=0 MASTER_ADDR=10.x.x.1 bash examples/ascend/mega_moe/run_ep64_node.sh"
  exit 1
fi

if [[ "${IS_FULL_SPEC}" == "1" ]]; then
  OUT_JSON="${OUT_JSON:-${OUT_DIR}/ep64_full_spec_results.json}"
  OUT_MD="${OUT_MD:-${OUT_DIR}/ep64_full_spec_summary.md}"
  OUT_CSV="${OUT_DIR}/ep64_full_spec_results.csv"
  LOG_FILE="${OUT_DIR}/ep64_full_spec_node${NODE_RANK}.log"
elif [[ "${IS_IMB_SWEEP}" == "1" ]]; then
  OUT_JSON="${OUT_JSON:-${OUT_DIR}/ep64_imbalance_results.json}"
  OUT_MD="${OUT_MD:-${OUT_DIR}/ep64_imbalance_summary.md}"
  OUT_CSV="${OUT_DIR}/ep64_imbalance_results.csv"
  LOG_FILE="${OUT_DIR}/ep64_imbalance_node${NODE_RANK}.log"
else
  OUT_JSON="${OUT_JSON:-${OUT_DIR}/ep64_results.json}"
  OUT_MD="${OUT_MD:-${OUT_DIR}/ep64_summary.md}"
  LOG_FILE="${OUT_DIR}/ep64_node${NODE_RANK}.log"
fi

echo "=== [EP64 RUN] node_rank=${NODE_RANK}/${NNODES} master=${MASTER_ADDR}:${MASTER_PORT} host=$(hostname) full_spec=${IS_FULL_SPEC} imb_sweep=${IS_IMB_SWEEP} ==="
echo "    out_json=${OUT_JSON} | log=${LOG_FILE}"

# shellcheck disable=SC2086
python3 -u "${SCRIPT_DIR}/bench_ep64_stage4.py" \
  --node-rank "${NODE_RANK}" \
  --num-nodes "${NNODES}" \
  --local-world-size "${LOCAL_WORLD_SIZE}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --output-json "${OUT_JSON}" \
  ${EXTRA_ARGS:-} \
  "${PASSTHROUGH[@]}" 2>&1 | tee "${LOG_FILE}"

if [[ "${NODE_RANK}" == "0" ]] && [[ -f "${OUT_JSON}" ]]; then
  if [[ "${IS_FULL_SPEC}" == "1" ]]; then
    echo ""
    echo "====================================================================="
    echo "DONE (FULL-SPEC 15-Shape RMSNorm)! Files on Node 0:"
    echo "  1) ${OUT_JSON}"
    echo "  2) ${OUT_MD}"
    echo "  3) ${OUT_CSV}"
    echo "  (optional full log: ${LOG_FILE})"
    echo "====================================================================="
  elif [[ "${IS_IMB_SWEEP}" == "1" ]]; then
    echo ""
    echo "====================================================================="
    echo "DONE (IMBALANCE-SWEEP 8-Tier No-EPLB)! Files on Node 0:"
    echo "  1) ${OUT_JSON}"
    echo "  2) ${OUT_MD}"
    echo "  3) ${OUT_CSV}"
    echo "  (optional full log: ${LOG_FILE})"
    echo "====================================================================="
  else
    echo ""
    echo "=== [EP64 SUMMARY] Generating Markdown report -> ${OUT_MD} ==="
    _PROXY_ARGS=()
    if [[ -f "${SCRIPT_DIR}/ep64_proxy_baseline_8card.json" ]]; then
      _PROXY_ARGS=(--proxy-json "${SCRIPT_DIR}/ep64_proxy_baseline_8card.json")
    fi
    python3 "${SCRIPT_DIR}/calibrate_proxy_from_ep64.py" \
      --ep64-json "${OUT_JSON}" \
      "${_PROXY_ARGS[@]}" \
      --out-md "${OUT_MD}"
    echo ""
    echo "====================================================================="
    echo "DONE! Please send back these 2 files from Node 0:"
    echo "  1) ${OUT_JSON}"
    echo "  2) ${OUT_MD}"
    echo "  (optional full log: ${LOG_FILE})"
    echo "====================================================================="
  fi
fi
