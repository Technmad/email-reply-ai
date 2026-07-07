#!/usr/bin/env bash
# Runs the full pipeline: dataset -> generate replies -> evaluate -> validate.
# Provider is auto-selected: Groq if GROQ_API_KEY is set, else Anthropic if
# ANTHROPIC_API_KEY is set, else the deterministic fallback generator.
# Any extra args are passed through to the generator, e.g.:
#   ./run_pipeline.sh --grounding zero-shot     # ablate retrieval grounding
set -e

cd "$(dirname "$0")"

echo "== 1/4: Building dataset =="
python3 data/generate_dataset.py

echo ""
echo "== 2/4: Generating replies =="
python3 generator/generate_replies.py "$@"

echo ""
echo "== 3/4: Evaluating replies =="
python3 evaluation/evaluate.py

echo ""
echo "== 4/4: Validating the metric =="
python3 evaluation/validate_metric.py

echo ""
echo "Done. See evaluation/report.md, evaluation/scores.json,"
echo "and evaluation/validation_report.md"
