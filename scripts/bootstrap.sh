#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'USAGE'
Usage:
  scripts/bootstrap.sh doctor
  scripts/bootstrap.sh sync
  scripts/bootstrap.sh smoke --base-url <url> --api-key <key> --model <model>
  scripts/bootstrap.sh bench [llm-bench args...]
  scripts/bootstrap.sh postprocess <runid>
  scripts/bootstrap.sh report <runid> [runid...]

Commands:
  doctor       Run llm-bench-doctor or a lightweight fallback check.
  sync         Initialize git submodules when metadata exists, then run uv sync.
  smoke        Forward to: uv run llm-bench-smoke ...
  bench        Forward to: uv run llm-bench ...
  postprocess  Forward to: uv run llm-bench-postprocess <runid>
  report       Forward to: uv run llm-bench-report <runid> [runid...]
USAGE
}

need_uv() {
  if ! command -v uv >/dev/null 2>&1; then
    echo "[FAIL] uv is not installed or not on PATH" >&2
    return 1
  fi
  echo "[OK] uv: $(uv --version)"
}

sync_deps() {
  if [[ -e .git && -f .gitmodules ]]; then
    echo "== git submodule update --init --recursive =="
    git submodule update --init --recursive || true
  else
    echo "== submodule step skipped =="
    echo "No .git/.gitmodules found in this directory; using clone fallback for missing dependencies."
  fi

  if [[ ! -d gorilla/berkeley-function-call-leaderboard ]]; then
    if [[ -e gorilla ]]; then
      echo "[FAIL] gorilla exists but does not contain berkeley-function-call-leaderboard" >&2
      exit 1
    fi
    echo "== clone gorilla fallback =="
    git clone https://github.com/ShishirPatil/gorilla.git gorilla
  fi
  if [[ ! -d tau2-bench ]]; then
    echo "== clone tau2-bench fallback =="
    git clone https://github.com/sierra-research/tau2-bench.git tau2-bench
  fi

  need_uv
  echo "== uv sync =="
  uv sync
}

cmd="${1:-}"
case "$cmd" in
  doctor)
    need_uv
    if uv run llm-bench-doctor; then
      exit 0
    fi
    exit 1
    ;;
  sync|bootstrap|setup)
    sync_deps
    ;;
  smoke)
    shift
    uv run llm-bench-smoke "$@"
    ;;
  bench)
    shift
    uv run llm-bench "$@"
    ;;
  postprocess)
    shift
    uv run llm-bench-postprocess "$@"
    ;;
  report)
    shift
    uv run llm-bench-report "$@"
    ;;
  -h|--help|help|"")
    usage
    ;;
  *)
    echo "unknown command: $cmd" >&2
    usage >&2
    exit 2
    ;;
esac
