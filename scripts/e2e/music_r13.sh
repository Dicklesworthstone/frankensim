#!/usr/bin/env bash
# R13 / Buffet Prestige clarinet e2e lane (IRP M6.1-W1c, bead pexfp.178):
# lowers the measured bore + tone-hole lattice for fingering b4 (concert A4)
# and renders natively via `music_render wind` without --seconds.
# See scripts/e2e/music_lane.sh for the contract.
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/music_lane.sh" --fixture r13-wind "$@"
