#!/usr/bin/env bash
# Bounded DSR/local entry point for issue #14. Uses the existing audio bench.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/ci/percussion_audio.sh --tests-only
  bash scripts/ci/percussion_audio.sh --renderer PATH --piece PIECE --out NEW_DIR \
    [--kit KIT_JSON] [--budget-seconds 3000]

Tests run for at most 120 seconds. A physical run requires one explicit piece
(snare also checks wires off), with an outer 3500-second limit and a 12 GiB
virtual-memory ceiling. The bench retains failed results and returns nonzero.
Use --help on apps/instrument-lab/tools/percussion_bench.py for kit choices.
PERCUSSION_PYTHON and PERCUSSION_TIMEOUT_BIN select Python and GNU timeout.
EOF
}

if [[ $# -eq 0 ]]; then
  usage >&2
  exit 2
fi
if [[ "$1" == --help || "$1" == -h ]]; then
  usage
  exit 0
fi

python_bin="${PERCUSSION_PYTHON:-python3}"
timeout_bin="${PERCUSSION_TIMEOUT_BIN:-}"
if [[ -z "$timeout_bin" ]]; then
  timeout_bin="$(command -v timeout || command -v gtimeout || true)"
fi
if [[ -z "$timeout_bin" ]] || ! command -v "$timeout_bin" >/dev/null; then
  echo 'Percussion lane requires GNU timeout (timeout or gtimeout).' >&2
  exit 2
fi
command -v "$python_bin" >/dev/null

# BEM frequency solves and the offline NumPy/SciPy analysis have separate
# thread controls. Do not inherit an unrestricted workstation setting.
export FRANKENSIM_BEM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

if [[ "$1" == --tests-only ]]; then
  if [[ $# -ne 1 ]]; then
    echo '--tests-only takes no render arguments.' >&2
    exit 2
  fi
  cd "$repo_root"
  exec "$timeout_bin" --signal=TERM --kill-after=10s 120s \
    "$python_bin" -m unittest discover -s apps/instrument-lab/tools -p 'test_percussion*.py'
fi

has_renderer=false
has_piece=false
for arg in "$@"; do
  case "$arg" in
    --renderer|--renderer=*) has_renderer=true ;;
    --piece|--piece=*) has_piece=true ;;
  esac
done
if [[ "$has_renderer" != true || "$has_piece" != true ]]; then
  echo 'A physical lane requires --renderer and one explicit --piece.' >&2
  exit 2
fi

# Keep stricter inherited limits. Refuse if the host cannot install the
# ceiling; never start an unbounded render after a resource-limit error.
memory_kib=$(ulimit -v)
if [[ "$memory_kib" == unlimited || "$memory_kib" -gt 12582912 ]]; then
  ulimit -v 12582912
fi

# The inner bench permits at most 3300 seconds shared by all strikes. Leave
# time to measure the last WAV and write receipts before the outer deadline.
# GNU timeout supervises the process group, including the native renderer.
exec "$timeout_bin" --signal=TERM --kill-after=10s 3500s \
  "$python_bin" "$repo_root/apps/instrument-lab/tools/percussion_bench.py" "$@"
