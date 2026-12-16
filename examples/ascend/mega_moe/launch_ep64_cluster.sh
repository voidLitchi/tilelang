#!/usr/bin/env bash
# Optional 1-command 8-node cluster launcher for EP64 TileLang Stage 4 Mega-MoE.
# Runs from Node 0 (or any host with passwordless SSH to all 8 nodes).
#
# Usage:
#   bash examples/ascend/mega_moe/launch_ep64_cluster.sh \
#     --hosts "10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4,10.0.0.5,10.0.0.6,10.0.0.7,10.0.0.8" \
#     --container <sglang_container_name> \
#     --repo <repo_path_inside_container>
#
# Optional flags:
#   --master-addr <ip>      (default: first host in --hosts)
#   --master-port <port>    (default: 29861)
#   --out-dir <path>        (default: <repo>/examples/ascend/mega_moe/ep64_out)
#   --ssh-user <user>       (default: current user)
#   --extra "<args>"        (forwarded to bench_ep64_stage4.py, e.g. "--no-t192")
#   --check-only            (run --check on all 8 nodes without launching benchmark)

set -euo pipefail

HOSTS_CSV=""
CONTAINER=""
REPO_IN_CTR=""
MASTER_ADDR=""
MASTER_PORT="29861"
OUT_DIR=""
SSH_USER=""
EXTRA_ARGS=""
CHECK_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hosts)       HOSTS_CSV="$2"; shift 2 ;;
    --container)   CONTAINER="$2"; shift 2 ;;
    --repo)        REPO_IN_CTR="$2"; shift 2 ;;
    --master-addr) MASTER_ADDR="$2"; shift 2 ;;
    --master-port) MASTER_PORT="$2"; shift 2 ;;
    --out-dir)     OUT_DIR="$2"; shift 2 ;;
    --ssh-user)    SSH_USER="$2"; shift 2 ;;
    --extra)       EXTRA_ARGS="$2"; shift 2 ;;
    --check-only)  CHECK_ONLY=1; shift ;;
    *) echo "[ERROR] Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ -z "${HOSTS_CSV}" || -z "${CONTAINER}" || -z "${REPO_IN_CTR}" ]]; then
  echo "Usage: $0 --hosts ip0,ip1,...,ip7 --container <name> --repo <path_in_container> [--master-addr <ip>] [--master-port 29861] [--out-dir <dir>] [--check-only]"
  exit 1
fi

IFS=',' read -r -a HOSTS <<< "${HOSTS_CSV}"
NNODES="${#HOSTS[@]}"
MASTER_ADDR="${MASTER_ADDR:-${HOSTS[0]}}"
OUT_DIR="${OUT_DIR:-${REPO_IN_CTR}/examples/ascend/mega_moe/ep64_out}"

echo "=== [EP64 CLUSTER LAUNCH] nodes=${NNODES} master=${MASTER_ADDR}:${MASTER_PORT} container=${CONTAINER} ==="

PIDS=()
for i in "${!HOSTS[@]}"; do
  H="${HOSTS[$i]}"
  TARGET="${SSH_USER:+${SSH_USER}@}${H}"
  if [[ "${CHECK_ONLY}" == "1" ]]; then
    echo "--- Checking node ${i} (${H}) ---"
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no "${TARGET}" \
      "docker exec '${CONTAINER}' bash '${REPO_IN_CTR}/examples/ascend/mega_moe/run_ep64_node.sh' --check"
  else
    REMOTE_CMD="docker exec -e NODE_RANK=${i} -e NNODES=${NNODES} -e MASTER_ADDR=${MASTER_ADDR} -e MASTER_PORT=${MASTER_PORT} -e OUT_DIR='${OUT_DIR}' -e EXTRA_ARGS='${EXTRA_ARGS}' '${CONTAINER}' bash '${REPO_IN_CTR}/examples/ascend/mega_moe/run_ep64_node.sh'"
    if [[ "${i}" == "0" ]]; then
      ssh -o BatchMode=yes -o StrictHostKeyChecking=no "${TARGET}" "${REMOTE_CMD}" &
    else
      ssh -o BatchMode=yes -o StrictHostKeyChecking=no "${TARGET}" "${REMOTE_CMD}" > "/tmp/ep64_launch_node${i}.log" 2>&1 &
    fi
    PIDS+=("$!")
  fi
done

if [[ "${CHECK_ONLY}" == "1" ]]; then
  echo "=== All ${NNODES} nodes passed preflight check! ==="
  exit 0
fi

FAIL=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "[ERROR] Node ${i} (${HOSTS[$i]}) exited with failure! Check /tmp/ep64_launch_node${i}.log"
    FAIL=1
  fi
done

if [[ "${FAIL}" != "0" ]]; then
  exit 1
fi
echo "=== All ${NNODES} nodes completed cleanly! Results on Node 0 (${HOSTS[0]}): ${OUT_DIR}/ep64_results.json & ep64_summary.md ==="
