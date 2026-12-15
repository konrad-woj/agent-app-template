#!/usr/bin/env bash
# Phase 3 fine-tuning in the bake-off's pinned environment (requirements-bakeoff.txt), from agent-app/.
# Arguments go to `python -m evals.decision_bench.finetune` (--config, --only, --models, --data, --force).
# Trains on datasets/*.teacher.yaml by default: generate them first with generate/teacher.py.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run --no-project --python 3.13 --exclude-newer 2026-11-14 \
    --with-requirements evals/decision_bench/requirements-bakeoff.txt \
    python -m evals.decision_bench.finetune "$@"
