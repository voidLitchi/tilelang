#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="run"
SYNC_MODE="0"
PASSTHROUGH=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --precompile)   MODE="precompile"; shift ;;
    --sync-mode)    SYNC_MODE="$2"; PASSTHROUGH+=("$1" "$2"); shift 2 ;;
    --sync-mode=*)  SYNC_MODE="${1#*=}"; PASSTHROUGH+=("$1"); shift ;;
    *)              PASSTHROUGH+=("$1"); shift ;;
  esac
done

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

export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${HCCL_SOCKET_IFNAME:-}" ]]; then export HCCL_SOCKET_IFNAME; fi
if [[ -n "${GLOO_SOCKET_IFNAME:-}" ]]; then export GLOO_SOCKET_IFNAME; fi
if [[ -n "${TP_SOCKET_IFNAME:-}" ]]; then export TP_SOCKET_IFNAME; fi
if [[ -n "${NODE_IP:-}" ]]; then
  export HCCL_IF_IP="${HCCL_IF_IP:-${NODE_IP}}"
fi
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-0}"
export PYTHONUNBUFFERED=1
export TORCH_CPP_LOG_LEVEL="${TORCH_CPP_LOG_LEVEL:-ERROR}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/tl_stage4_inst_prof_v4_cache}"
mkdir -p "${TILELANG_CACHE_DIR}"

NNODES="${NNODES:-8}"
LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-8}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"
MASTER_ADDR="${MASTER_ADDR:-141.61.141.14}"
MASTER_PORT="${MASTER_PORT:-29881}"
SUFFIX="overlap"
if [[ "${SYNC_MODE}" == "1" ]]; then
  SUFFIX="pipesync"
fi
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/inst_prof_v4_${SUFFIX}}"
mkdir -p "${OUT_DIR}"

if [[ "${MODE}" == "precompile" ]]; then
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -u "${SCRIPT_DIR}/bench_ep64_inst_prof.py" \
    --num-nodes "${NNODES}" \
    --local-world-size "${LOCAL_WORLD_SIZE}" \
    --precompile-only \
    "${PASSTHROUGH[@]}"
  exit 0
fi

LOG_FILE="${OUT_DIR}/prof_node${NODE_RANK}.log"
echo "=== [EP64-INST-PROF v4] node_rank=${NODE_RANK}/${NNODES} sync=${SYNC_MODE} master=${MASTER_ADDR}:${MASTER_PORT} host=$(hostname) ==="
echo "    out_dir=${OUT_DIR} | log=${LOG_FILE}"

python3 -u "${SCRIPT_DIR}/bench_ep64_inst_prof.py" \
  --node-rank "${NODE_RANK}" \
  --num-nodes "${NNODES}" \
  --local-world-size "${LOCAL_WORLD_SIZE}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  --out-dir "${OUT_DIR}" \
  "${PASSTHROUGH[@]}" 2>&1 | tee "${LOG_FILE}"
