#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/sidecar_run.sh [--detach]

  --detach  Start the sidecar in the background and write its PID/log paths.
EOF
}

detach=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --detach)
      detach=true
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[sidecar-run] ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
  shift
done

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

: "${API_HOST:=127.0.0.1}"
: "${API_PORT:=8288}"
: "${API_RELOAD:=false}"
: "${SIDECAR_INFERENCE_BACKEND:=custom_export}"
: "${SIDECAR_COREML_MODEL_PATH:=models/saved/coreml/ensemble_proxy.mlpackage}"
: "${SIDECAR_CUSTOM_EXPORT_PATH:=models/saved/custom_proxy/ensemble_proxy_v1.json}"
: "${SIDECAR_PYTHON_VERSION:=3.12}"
: "${SIDECAR_FORCE_INSTALL_DEPS:=false}"
: "${SIDECAR_BOOTSTRAP_VENV:=false}"
: "${SIDECAR_PYTHON_BIN:=python3.12}"
: "${SIDECAR_LOG_DIR:=$ROOT_DIR/logs/sidecar}"
: "${SIDECAR_PID_FILE:=$SIDECAR_LOG_DIR/sidecar.pid}"
: "${SIDECAR_READY_TIMEOUT_SECS:=30}"

if [[ ! "$API_PORT" =~ ^[0-9]+$ ]] || ((API_PORT < 1 || API_PORT > 65535)); then
  echo "[sidecar-run] ERROR: API_PORT must be an integer in [1, 65535]" >&2
  exit 2
fi
if [[ ! "$SIDECAR_READY_TIMEOUT_SECS" =~ ^[0-9]+$ ]] || ((SIDECAR_READY_TIMEOUT_SECS < 1)); then
  echo "[sidecar-run] ERROR: SIDECAR_READY_TIMEOUT_SECS must be a positive integer" >&2
  exit 2
fi
if ! command -v lsof >/dev/null 2>&1; then
  echo "[sidecar-run] ERROR: lsof is required for safe port ownership checks" >&2
  exit 1
fi
port_owners="$(lsof -tiTCP:"$API_PORT" -sTCP:LISTEN 2>/dev/null || true)"
if [[ -n "$port_owners" ]]; then
  echo "[sidecar-run] ERROR: port $API_PORT is already owned by PID(s): ${port_owners//$'\n'/,}" >&2
  echo "[sidecar-run] Refusing to stop an existing process implicitly" >&2
  exit 1
fi

sidecar_pid=""
sidecar_pgid=""
sidecar_cleanup_required=false
launch_lock_dir=""
release_sidecar_launch_lock() {
  if [[ -n "$launch_lock_dir" ]]; then
    rmdir "$launch_lock_dir" 2>/dev/null || true
  fi
}
remove_owned_pid_file() {
  local recorded_pid=""
  if [[ -n "$sidecar_pid" && -f "$SIDECAR_PID_FILE" ]]; then
    IFS= read -r recorded_pid < "$SIDECAR_PID_FILE" || true
    if [[ "$recorded_pid" == "$sidecar_pid" ]]; then
      rm -f "$SIDECAR_PID_FILE"
    fi
  fi
}
sidecar_group_alive() {
  [[ "$sidecar_pgid" =~ ^[0-9]+$ && "$sidecar_pgid" == "$sidecar_pid" ]] || return 1
  kill -0 -- "-$sidecar_pgid" 2>/dev/null
}
stop_sidecar_group() {
  if [[ ! "$sidecar_pgid" =~ ^[0-9]+$ || "$sidecar_pgid" != "$sidecar_pid" ]]; then
    return 1
  fi
  if sidecar_group_alive; then
    kill -TERM -- "-$sidecar_pgid" 2>/dev/null || true
    for _ in {1..20}; do
      if ! sidecar_group_alive; then
        break
      fi
      sleep 0.1
    done
  fi
  if sidecar_group_alive; then
    kill -KILL -- "-$sidecar_pgid" 2>/dev/null || true
  fi
  if [[ -n "$sidecar_pid" ]]; then
    wait "$sidecar_pid" 2>/dev/null || true
  fi
  for _ in {1..20}; do
    if ! sidecar_group_alive; then
      return 0
    fi
    sleep 0.1
  done
  return 1
}
cleanup_detached_launch_on_exit() {
  local exit_status=$?
  local candidate_pgid=""
  if [[ "$sidecar_cleanup_required" == "true" ]]; then
    if [[ -z "$sidecar_pgid" && "$sidecar_pid" =~ ^[0-9]+$ ]]; then
      candidate_pgid="$(ps -p "$sidecar_pid" -o pgid= 2>/dev/null | tr -d '[:space:]' || true)"
      if [[ "$candidate_pgid" == "$sidecar_pid" ]]; then
        sidecar_pgid="$candidate_pgid"
      fi
    fi
    if stop_sidecar_group; then
      remove_owned_pid_file
      sidecar_cleanup_required=false
    else
      echo "[sidecar-run] ERROR: sidecar process group could not be verified or survived cleanup; preserving PID file" >&2
    fi
  fi
  release_sidecar_launch_lock
  return "$exit_status"
}
if [[ "$detach" == "true" ]]; then
  health_host="$API_HOST"
  if [[ "$health_host" == "0.0.0.0" ]]; then
    health_host="127.0.0.1"
  elif [[ "$health_host" == "::" ]]; then
    health_host="::1"
  fi
  health_url_host="$health_host"
  if [[ "$health_url_host" == *:* ]]; then
    health_url_host="[$health_url_host]"
  fi
  expected_health_url="http://$health_url_host:$API_PORT/health"
  if [[ -n "${SIDECAR_HEALTH_URL+x}" && "$SIDECAR_HEALTH_URL" != "$expected_health_url" ]]; then
    echo "[sidecar-run] ERROR: SIDECAR_HEALTH_URL must match the verified sidecar endpoint $expected_health_url" >&2
    exit 2
  fi
  SIDECAR_HEALTH_URL="$expected_health_url"
  mkdir -p "$SIDECAR_LOG_DIR" "$(dirname "$SIDECAR_PID_FILE")"
  launch_lock_dir="${SIDECAR_PID_FILE}.launch.lock"
  if ! mkdir "$launch_lock_dir" 2>/dev/null; then
    echo "[sidecar-run] ERROR: sidecar launch already in progress (lock=$launch_lock_dir)" >&2
    exit 1
  fi
  trap cleanup_detached_launch_on_exit EXIT
fi

# Backward/typo-compatible alias: some shells export ENABLE_STUB instead of ENSEMBLE_STUB.
# Only apply if ENSEMBLE_STUB is unset.
if [[ -z "${ENSEMBLE_STUB+x}" && -n "${ENABLE_STUB:-}" ]]; then
  export ENSEMBLE_STUB="$ENABLE_STUB"
fi

# Default to full ensemble mode (set ENSEMBLE_STUB=true for lightweight stub mode).
: "${ENSEMBLE_STUB:=false}"

echo "[sidecar-run] root: $ROOT_DIR"
echo "[sidecar-run] API_HOST=$API_HOST API_PORT=$API_PORT API_RELOAD=$API_RELOAD ENSEMBLE_STUB=$ENSEMBLE_STUB"
echo "[sidecar-run] SIDECAR_INFERENCE_BACKEND=$SIDECAR_INFERENCE_BACKEND SIDECAR_COREML_MODEL_PATH=$SIDECAR_COREML_MODEL_PATH SIDECAR_CUSTOM_EXPORT_PATH=$SIDECAR_CUSTOM_EXPORT_PATH"

BOOTSTRAP_VENV_FLAG="$(printf '%s' "$SIDECAR_BOOTSTRAP_VENV" | tr '[:upper:]' '[:lower:]')"
if [[ "$BOOTSTRAP_VENV_FLAG" == "true" ]]; then
  echo "[sidecar-run] Ensuring virtualenv + deps"
  REQ_HASH_FILE=".venv/.requirements.sha256"
  REQ_HASH="$(shasum -a 256 requirements.txt | awk '{print $1}')"
  INSTALL_DEPS=false
  FORCE_INSTALL_FLAG="$(printf '%s' "$SIDECAR_FORCE_INSTALL_DEPS" | tr '[:upper:]' '[:lower:]')"
  if [[ "$FORCE_INSTALL_FLAG" == "true" ]]; then
    INSTALL_DEPS=true
  elif [[ ! -f "$REQ_HASH_FILE" ]]; then
    INSTALL_DEPS=true
  elif [[ "$(cat "$REQ_HASH_FILE" 2>/dev/null || true)" != "$REQ_HASH" ]]; then
    INSTALL_DEPS=true
  fi

  if command -v uv >/dev/null 2>&1; then
    uv venv --allow-existing --python "$SIDECAR_PYTHON_VERSION" .venv >/dev/null
    # shellcheck disable=SC1091
    source .venv/bin/activate
    SIDECAR_PYTHON_BIN=python
    if [[ "$INSTALL_DEPS" == "true" ]]; then
      echo "[sidecar-run] Installing requirements via uv (force=$SIDECAR_FORCE_INSTALL_DEPS)"
      uv pip install -r requirements.txt
      printf '%s\n' "$REQ_HASH" > "$REQ_HASH_FILE"
    else
      echo "[sidecar-run] Requirements unchanged; skipping dependency install"
    fi
  else
    python3 -m venv .venv
    # shellcheck disable=SC1091
    source .venv/bin/activate
    SIDECAR_PYTHON_BIN=python
    if [[ "$INSTALL_DEPS" == "true" ]]; then
      echo "[sidecar-run] Installing requirements via pip (force=$SIDECAR_FORCE_INSTALL_DEPS)"
      pip install -r requirements.txt
      printf '%s\n' "$REQ_HASH" > "$REQ_HASH_FILE"
    else
      echo "[sidecar-run] Requirements unchanged; skipping dependency install"
    fi
  fi
else
  echo "[sidecar-run] Using current Python environment (set SIDECAR_BOOTSTRAP_VENV=true to rebuild .venv)"
fi

if ! command -v "$SIDECAR_PYTHON_BIN" >/dev/null 2>&1; then
  echo "[sidecar-run] ERROR: Python interpreter not found: $SIDECAR_PYTHON_BIN" >&2
  exit 1
fi
echo "[sidecar-run] Python interpreter: $(command -v "$SIDECAR_PYTHON_BIN")"

if [[ "$detach" == "true" ]]; then
  if ! command -v curl >/dev/null 2>&1; then
    echo "[sidecar-run] ERROR: curl is required for detached readiness checks" >&2
    exit 1
  fi
  mkdir -p "$SIDECAR_LOG_DIR" "$(dirname "$SIDECAR_PID_FILE")"
  if [[ -f "$SIDECAR_PID_FILE" ]]; then
    existing_pid=""
    IFS= read -r existing_pid < "$SIDECAR_PID_FILE" || true
    if [[ "$existing_pid" =~ ^[0-9]+$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
      echo "[sidecar-run] WARNING: replacing stale PID file without signaling live PID $existing_pid" >&2
    fi
  fi

  stdout_log="$SIDECAR_LOG_DIR/sidecar.out.log"
  stderr_log="$SIDECAR_LOG_DIR/sidecar.err.log"
  set -m
  nohup "$SIDECAR_PYTHON_BIN" -m src.api.fastapi_server \
    >>"$stdout_log" 2>>"$stderr_log" </dev/null &
  sidecar_pid=$!
  sidecar_cleanup_required=true
  printf '%s\n' "$sidecar_pid" > "$SIDECAR_PID_FILE"
  set +m

  sidecar_pgid=""
  for _ in {1..20}; do
    sidecar_pgid="$(ps -p "$sidecar_pid" -o pgid= 2>/dev/null | tr -d '[:space:]' || true)"
    if [[ -n "$sidecar_pgid" ]]; then
      break
    fi
    sleep 0.05
  done
  if [[ "$sidecar_pgid" != "$sidecar_pid" ]]; then
    echo "[sidecar-run] ERROR: failed to isolate detached sidecar process group" >&2
    echo "[sidecar-run] Preserving PID file because process-group ownership was not verified" >&2
    exit 1
  fi

  ready=false
  deadline=$((SECONDS + SIDECAR_READY_TIMEOUT_SECS))
  while ((SECONDS < deadline)); do
    if ! kill -0 "$sidecar_pid" 2>/dev/null; then
      child_rc=0
      wait "$sidecar_pid" || child_rc=$?
      echo "[sidecar-run] ERROR: detached sidecar exited before readiness (status=$child_rc)" >&2
      if stop_sidecar_group; then
        remove_owned_pid_file
        sidecar_cleanup_required=false
      else
        echo "[sidecar-run] ERROR: sidecar process group $sidecar_pgid survived cleanup; preserving PID file" >&2
      fi
      exit 1
    fi

    listener_owned=false
    while IFS= read -r listener_pid; do
      listener_pgid="$(ps -p "$listener_pid" -o pgid= 2>/dev/null | tr -d '[:space:]' || true)"
      if [[ "$listener_pgid" == "$sidecar_pgid" ]]; then
        listener_owned=true
        break
      fi
    done < <(lsof -tiTCP:"$API_PORT" -sTCP:LISTEN 2>/dev/null || true)
    if [[ "$listener_owned" == "true" ]] && curl -fsS --noproxy '*' --max-time 1 -- "$SIDECAR_HEALTH_URL" >/dev/null; then
      ready=true
      break
    fi
    sleep 0.1
  done

  if [[ "$ready" != "true" ]]; then
    echo "[sidecar-run] ERROR: detached sidecar did not become ready within ${SIDECAR_READY_TIMEOUT_SECS}s" >&2
    if stop_sidecar_group; then
      remove_owned_pid_file
      sidecar_cleanup_required=false
    else
      echo "[sidecar-run] ERROR: sidecar process group $sidecar_pgid survived cleanup; preserving PID file" >&2
    fi
    exit 1
  fi

  sidecar_cleanup_required=false
  echo "[sidecar-run] Detached sidecar ready PID=$sidecar_pid health=$SIDECAR_HEALTH_URL"
  echo "[sidecar-run] PID file: $SIDECAR_PID_FILE"
  echo "[sidecar-run] stdout: $stdout_log"
  echo "[sidecar-run] stderr: $stderr_log"
  exit 0
fi

echo "[sidecar-run] Starting sidecar (Ctrl+C to stop)"
exec "$SIDECAR_PYTHON_BIN" -m src.api.fastapi_server
