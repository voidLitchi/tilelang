#!/usr/bin/env bash
# Generic Single-Node (EP8) & Multi-Node (EP16/EP32/EP64) Launcher for TileLang Stage 4 Mega-MoE.
# Zero hardcoded server IPs or user paths.
#
# Quick usage:
#   1) CPU-only environment preflight check (zero NPU lock):
#        bash run_test.sh --check
#   2) Optional CPU-only offline precompile:
#        NNODES=8 SHAPES="4,8,12,16,24,32,48,64,96,128" bash run_test.sh --precompile
#   3) Single-node 8-card (EP8) smoke & benchmark (defaults: NNODES=1, MASTER_ADDR=127.0.0.1, SHAPES=96):
#        bash run_test.sh
#   4) Multi-node (e.g. 8-node 64-card EP64) — run simultaneously on all nodes with NODE_RANK=0..7:
#        NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> bash run_test.sh
#   5) Full 10-shape EP64 matrix:
#        NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> \
#          SHAPES="4,8,12,16,24,32,48,64,96,128" WARMUPS=5 TESTS=16 bash run_test.sh
#
# Optional env vars:
#   NNODES=1                      (number of nodes; 1=single-node EP8, 8=multi-node EP64)
#   LOCAL_WORLD_SIZE=8            (NPUs per node)
#   NODE_RANK=0                   (0..NNODES-1; auto-reads RUN_NODE_ID or RANK if set)
#   MASTER_ADDR=127.0.0.1         (Node 0 IP; required when NNODES > 1)
#   MASTER_PORT=29863             (TCP rendezvous port)
#   SHAPES=96                     (comma-separated T list, e.g. "4,8,12,16,24,32,48,64,96,128")
#   MODE=rmsnorm|sglang           (default: rmsnorm)
#   B3_MODE=auto|off|force        (default: auto — runtime-gated B3)
#   ROUTING=uniform|skew          (default: uniform)
#   WARMUPS=3  TESTS=8            (benchmark warmups & repeats)
#   OUT_DIR=./test_out            (output directory for JSON / CSV / Markdown summary)
#   TILELANG_PATH=<dir>           (optional: path to TileLang source/build root)
#   DEEP_GEMM_PATH=<dir>          (optional: path to DeepGEMM-Ascend build)
#   EXTRA_ARGS="..."              (forwarded to test_mega_moe_stage4.py, e.g. "--compare-ascendc --check-b0-parity")

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

ACTION="run"
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)      ACTION="check"; shift ;;
    --precompile) ACTION="precompile"; shift ;;
    *)            PASSTHROUGH+=("$1"); shift ;;
  esac
done

# 1. Auto-source CANN if bisheng is not already in PATH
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

# 2. Configure PYTHONPATH (honor optional DEEP_GEMM_PATH / TILELANG_PATH)
_PREPEND_PY=""
if [[ -n "${DEEP_GEMM_PATH:-}" ]]; then
  _PREPEND_PY="${DEEP_GEMM_PATH}:"
fi
if [[ -n "${TILELANG_PATH:-}" ]]; then
  _PREPEND_PY="${_PREPEND_PY}${TILELANG_PATH}:"
fi
export PYTHONPATH="${_PREPEND_PY}${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# 3. Runtime, HCCL & node-local cache/tmp defaults (avoid NFS SIGBUS & /tmp exhaustion)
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

# 4. Auto-probe bisheng C++20 (<utility> / GCC 13 stl_pair.h) compatibility
_BISHENG_CXX20_STATUS="skipped"
if command -v bisheng >/dev/null 2>&1; then
  _probe_src="${TMPDIR}/tl_bisheng_probe_$$.asc"
  _probe_obj="${TMPDIR}/tl_bisheng_probe_$$.o"
  printf '#include <utility>\n#include <type_traits>\nstatic_assert(sizeof(std::pair<int,int>) > 0);\n' > "${_probe_src}"
  if bisheng --npu-arch=dav-3510 --cce-aicore-only -std=c++20 "${_probe_src}" -o "${_probe_obj}" >/dev/null 2>&1; then
    _BISHENG_CXX20_STATUS="OK (default)"
  elif [[ -z "${CPLUS_INCLUDE_PATH:-}" ]]; then
    _BISHENG_CXX20_STATUS="FAIL (GCC 13 stl_pair.h; no GCC 11/12/10 headers found)"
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
          _BISHENG_CXX20_STATUS="OK (auto-switched to GCC ${_gcc_ver} headers)"
          break
        fi
      fi
    done
  else
    _BISHENG_CXX20_STATUS="FAIL (with user CPLUS_INCLUDE_PATH=${CPLUS_INCLUDE_PATH})"
  fi
  rm -f "${_probe_src}" "${_probe_obj}"
fi

# 5. Preflight check mode (CPU-only, zero NPU lock)
if [[ "${ACTION}" == "check" ]]; then
  echo "=== [MEGA-MOE PREFLIGHT CHECK] host=$(hostname) ==="
  echo "  SCRIPT_DIR         = ${SCRIPT_DIR}"
  echo "  ASCEND_HOME_PATH   = ${ASCEND_HOME_PATH:-<unset>}"
  echo "  bisheng            = $(command -v bisheng || echo MISSING)"
  echo "  g++                = $(command -v g++ || echo MISSING)"
  echo "  CPLUS_INCLUDE_PATH = ${CPLUS_INCLUDE_PATH:-<default>}"
  echo "  bisheng C++20      = ${_BISHENG_CXX20_STATUS}"
  echo "  TILELANG_CACHE_DIR = ${TILELANG_CACHE_DIR}"
  echo "  TMPDIR             = ${TMPDIR}"
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 - <<'PY'
import sys
for mod in ("torch", "torch_npu", "deep_gemm", "tilelang"):
    try:
        m = __import__(mod)
        print(f"  [OK]   import {mod:<10s} -> {getattr(m, '__file__', 'builtin')}")
    except Exception as e:
        print(f"  [FAIL] import {mod:<10s} -> {e}")
        if mod in ("torch", "torch_npu", "tilelang"):
            sys.exit(2)
import tilelang_mega_moe_stage4 as s4
s4.ensure_urma_lib()
print(f"  [OK]   URMA helper -> {s4.TL_URMA_SO_PATH}")
print("\n=== PREFLIGHT PASSED ===")
PY
  exit 0
fi

NNODES="${NNODES:-1}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-${RUN_NODE_ID:-${RANK:-0}}}"
MASTER_ADDR="${MASTER_ADDR:-}"
MASTER_PORT="${MASTER_PORT:-29863}"
SHAPES="${SHAPES:-96}"
BENCH_MODE="${MODE:-rmsnorm}"
B3_MODE="${B3_MODE:-auto}"
ROUTING="${ROUTING:-uniform}"
WARMUPS="${WARMUPS:-3}"
TESTS="${TESTS:-8}"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/test_out}"
mkdir -p "${OUT_DIR}"

if [[ "${ACTION}" == "precompile" ]]; then
  echo "=== [MEGA-MOE PRECOMPILE] NNODES=${NNODES}x${LOCAL_WORLD_SIZE} shapes=${SHAPES} mode=${BENCH_MODE} b3=${B3_MODE} ==="
  # shellcheck disable=SC2086
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -u "${SCRIPT_DIR}/test_mega_moe_stage4.py" \
    --num-nodes "${NNODES}" \
    --local-world-size "${LOCAL_WORLD_SIZE}" \
    --shapes "${SHAPES}" \
    --mode "${BENCH_MODE}" \
    --b3-mode "${B3_MODE}" \
    --precompile-only \
    ${EXTRA_ARGS:-} \
    "${PASSTHROUGH[@]}"
  exit 0
fi

if [[ -z "${MASTER_ADDR}" ]]; then
  if [[ "${NNODES}" == "1" ]]; then
    MASTER_ADDR="127.0.0.1"
  else
    echo "[ERROR] MASTER_ADDR is required when NNODES=${NNODES} > 1." >&2
    echo "Example: NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> bash run_test.sh" >&2
    exit 1
  fi
fi

LOG_FILE="${OUT_DIR}/test_node${NODE_RANK}.log"
echo "=== [MEGA-MOE RUN] node_rank=${NODE_RANK}/${NNODES} (local=${LOCAL_WORLD_SIZE}) master=${MASTER_ADDR}:${MASTER_PORT} host=$(hostname) ==="
echo "    shapes=${SHAPES} mode=${BENCH_MODE} b3=${B3_MODE} routing=${ROUTING} warmups=${WARMUPS} tests=${TESTS}"
echo "    out_dir=${OUT_DIR} | log=${LOG_FILE}"

# shellcheck disable=SC2086
python3 -u "${SCRIPT_DIR}/test_mega_moe_stage4.py" \
  --num-nodes "${NNODES}" \
  --local-world-size "${LOCAL_WORLD_SIZE}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --shapes "${SHAPES}" \
  --mode "${BENCH_MODE}" \
  --b3-mode "${B3_MODE}" \
  --routing "${ROUTING}" \
  --warmups "${WARMUPS}" \
  --tests "${TESTS}" \
  --out-dir "${OUT_DIR}" \
  ${EXTRA_ARGS:-} \
  "${PASSTHROUGH[@]}" 2>&1 | tee "${LOG_FILE}"

if [[ "${NODE_RANK}" == "0" ]] && [[ -f "${OUT_DIR}/test_summary.md" ]]; then
  echo ""
  echo "====================================================================="
  echo "DONE! Results saved on Node 0:"
  echo "  1) ${OUT_DIR}/test_summary.md"
  echo "  2) ${OUT_DIR}/test_results.csv"
  echo "  3) ${OUT_DIR}/test_results.json"
  echo "  4) ${LOG_FILE}"
  echo "====================================================================="
fi
