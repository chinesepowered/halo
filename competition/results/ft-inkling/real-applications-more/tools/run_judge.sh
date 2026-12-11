#!/usr/bin/env bash
# Judge one run's seed-0 replies: judge_attribution.py (prompts and rubric unchanged) through the first trial's
# tools/judge_trial.py, which sends every reply that does not open with the abstention sentence. DeepSeek-V4-Pro on
# Nebius Token Factory, $0.30 at most per run. Verdicts go to judge/<label>_<side>_<name>.jsonl, calls to
# judge/ledger.jsonl and the log to judge/judge.log. The key is read from its file and never printed.
#   bash tools/run_judge.sh <grounded code dir> runs/<label>/<side>/<name> <Nebius key file>
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
code="$1"
run="$2"
key="$3"
name="$(echo "${run#runs/}" | tr '/' '_')"
PYTHONDONTWRITEBYTECODE=1 python "$here/../real-applications/tools/judge_trial.py" "$code" judge \
    --run-dir "$here/$run" --items "$here/../real-applications/items.jsonl" --seed 0 \
    --base-url https://api.tokenfactory.nebius.com/v1 --model deepseek-ai/DeepSeek-V4-Pro-0813 --key-file "$key" \
    --price-in 1.32 --price-out 3.96 --max-usd 0.3 \
    --verdicts "$here/judge/$name.jsonl" --ledger "$here/judge/ledger.jsonl" 2>&1 \
    | grep --line-buffered -v 'HTTP Request' | tee -a "$here/judge/judge.log"
