#!/usr/bin/env bash
# Single-Node (EP8) & Multi-Node (EP64) Launcher for Chained MegaGate + Mega-MoE EPLB Benchmark.
#
# Quick usage:
#   1) Single-node 8-card (EP8, 32-AIC, RMSNorm, uniform + hotspot):
#        bash run_eplb_chain.sh
#   2) Optional CPU-only offline precompile for EP64 (zero NPU lock):
#        NNODES=8 bash run_eplb_chain.sh --precompile
#   3) Multi-node 8x8 (EP64, 32-AIC, RMSNorm, URMA+E2+B3) — run on all 8 nodes:
#        NNODES=8 NODE_RANK=$RUN_NODE_ID MASTER_ADDR=<NODE0_IP> bash run_eplb_chain.sh
#
# Optional env vars:
#   NNODES=1 | 8                  (default: 1)
#   LOCAL_WORLD_SIZE=8            (default: 8)
#   NODE_RANK=0                   (auto-reads RUN_NODE_ID or RANK)
#   MASTER_ADDR=127.0.0.1         (Node 0 IP; required when NNODES > 1)
#   MASTER_PORT=29873             (default: 29873)
#   TOKENS=96                     (default: 96)
#   NUM_AI_CORES=32               (default: 32; set 36 on 36-AIC cards)
#   MODE=rmsnorm|sglang           (default: rmsnorm)
#   SCENARIOS="uniform,hotspot"   (default: "uniform,hotspot")
#   HOTSPOT_BIAS=0.18             (default: 0.18 -> ~2.5x-3.5x realistic hotspot imbalance)
#   WARMUPS=3  TESTS=8            (default: 3 / 8)
#   OUT_DIR=./eplb_chain_out      (default: ./eplb_chain_out)
#   TILELANG_PATH=<dir>           (optional)
#   DEEP_GEMM_PATH=<dir>          (optional)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ACTION="run"
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --precompile) ACTION="precompile"; shift ;;
    *)            PASSTHROUGH+=("$1"); shift ;;
  esac
done

# 1. Auto-source CANN if bisheng is not in PATH or libhccl.so is missing from LD_LIBRARY_PATH
if [[ -z "${ASCEND_HOME_PATH:-}" ]] || [[ ! -x "${ASCEND_HOME_PATH}/bin/bisheng" ]] || [[ "${LD_LIBRARY_PATH:-}" != *"Ascend"*lib64* ]]; then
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
if [[ -d /usr/local/Ascend/driver/lib64 ]]; then
  export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# 2. Configure PYTHONPATH
_PREPEND_PY=""
if [[ -n "${DEEP_GEMM_PATH:-}" ]]; then
  _PREPEND_PY="${DEEP_GEMM_PATH}:"
fi
if [[ -n "${TILELANG_PATH:-}" ]]; then
  _PREPEND_PY="${_PREPEND_PY}${TILELANG_PATH}:"
fi
export PYTHONPATH="${_PREPEND_PY}${SCRIPT_DIR}:${SCRIPT_DIR}/megagate_unified${PYTHONPATH:+:${PYTHONPATH}}"

# 3. Runtime, HCCL & node-local cache/tmp defaults
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-ERROR}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
_LOCAL_BASE="/home/${USER:-root}"
if [[ ! -w "${_LOCAL_BASE}" ]]; then
  _LOCAL_BASE="/tmp"
fi
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-${_LOCAL_BASE}/tl_local_cache}"
export TMPDIR="${TMPDIR:-${_LOCAL_BASE}/tl_local_tmp}"
mkdir -p "${TILELANG_CACHE_DIR}" "${TMPDIR}"

# 4. Auto-probe bisheng C++20 GCC 13 stl_pair.h compatibility
if command -v bisheng >/dev/null 2>&1 && [[ -z "${CPLUS_INCLUDE_PATH:-}" ]]; then
  _probe_src="${TMPDIR}/tl_bisheng_probe_$$.asc"
  _probe_obj="${TMPDIR}/tl_bisheng_probe_$$.o"
  printf '#include <utility>\n#include <type_traits>\nstatic_assert(sizeof(std::pair<int,int>) > 0);\n' > "${_probe_src}"
  if ! bisheng --npu-arch=dav-3510 --cce-aicore-only -std=c++20 "${_probe_src}" -o "${_probe_obj}" >/dev/null 2>&1; then
    for _gcc_ver in 11 12 10; do
      if [[ -d "/usr/include/c++/${_gcc_ver}" ]]; then
        _cand_inc="/usr/include/c++/${_gcc_ver}"
        if [[ -d "/usr/include/aarch64-linux-gnu/c++/${_gcc_ver}" ]]; then
          _cand_inc="${_cand_inc}:/usr/include/aarch64-linux-gnu/c++/${_gcc_ver}"
        elif [[ -d "/usr/include/x86_64-linux-gnu/c++/${_gcc_ver}" ]]; then
          _cand_inc="${_cand_inc}:/usr/include/x86_64-linux-gnu/c++/${_gcc_ver}"
        fi
        if CPLUS_INCLUDE_PATH="${_cand_inc}" bisheng --npu-arch=dav-3510 --cce-aicore-only -std=c++20 "${_probe_src}" -o "${_probe_obj}" >/dev/null 2>&1; then
          export CPLUS_INCLUDE_PATH="${_cand_inc}"
          break
        fi
      fi
    done
  fi
  rm -f "${_probe_src}" "${_probe_obj}"
fi

# 5. Parameters
NNODES="${NNODES:-1}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-${RUN_NODE_ID:-${RANK:-0}}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29873}"
TOKENS="${TOKENS:-96}"
NUM_AI_CORES="${NUM_AI_CORES:-32}"
MODE="${MODE:-rmsnorm}"
SCENARIOS="${SCENARIOS:-uniform,hotspot}"
HOTSPOT_BIAS="${HOTSPOT_BIAS:-0.18}"
WARMUPS="${WARMUPS:-3}"
TESTS="${TESTS:-8}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/eplb_chain_out}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [[ "${ACTION}" == "precompile" ]]; then
  exec "${PYTHON_BIN}" "${SCRIPT_DIR}/test_eplb_chain.py" \
    --precompile-only \
    --num-nodes "${NNODES}" \
    --local-world-size "${LOCAL_WORLD_SIZE}" \
    --tokens "${TOKENS}" \
    --num-ai-cores "${NUM_AI_CORES}" \
    --mode "${MODE}" \
    ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
fi

mkdir -p "${OUT_DIR}"
LOG_FILE="${OUT_DIR}/eplb_chain_node${NODE_RANK}.log"
echo "=== [EPLB CHAIN RUN] node_rank=${NODE_RANK}/${NNODES} master=${MASTER_ADDR}:${MASTER_PORT} cores=${NUM_AI_CORES} mode=${MODE} T=${TOKENS} ==="
echo "    out_dir=${OUT_DIR} | log=${LOG_FILE}"

"${PYTHON_BIN}" "${SCRIPT_DIR}/test_eplb_chain.py" \
  --num-nodes "${NNODES}" \
  --node-rank "${NODE_RANK}" \
  --local-world-size "${LOCAL_WORLD_SIZE}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --tokens "${TOKENS}" \
  --num-ai-cores "${NUM_AI_CORES}" \
  --mode "${MODE}" \
  --scenarios "${SCENARIOS}" \
  --hotspot-bias "${HOTSPOT_BIAS}" \
  --warmups "${WARMUPS}" \
  --tests "${TESTS}" \
  --out-dir "${OUT_DIR}" \
  ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"} \
  2>&1 | tee "${LOG_FILE}"
