#!/usr/bin/env bash
# Phase 2 zero-shot bake-off in its pinned environment (requirements-bakeoff.txt), from agent-app/.
# Arguments go to `python -m evals.decision_bench.bakeoff` (--models, --skip-latency, --out, --resume).
# The first run downloads about 6 GB of model weights into the Hugging Face cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run --no-project --python 3.13 --exclude-newer 2026-11-14 \
    --with-requirements evals/decision_bench/requirements-bakeoff.txt \
    python -m evals.decision_bench.bakeoff "$@"
