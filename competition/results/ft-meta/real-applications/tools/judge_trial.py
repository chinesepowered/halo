"""Run the pipeline's attribution judge (judge_attribution.py, unchanged prompts and parsing) on this trial's replies.

The judge sends only answers to items the deterministic scorer counts as answerable, and this trial's items are all
marked unanswerable for the scorer (they have no gold answers). This wrapper makes the scorer report every item as
answerable to the judge's case selection, so every non-abstaining answer is judged; nothing else changes.

Usage: python judge_trial.py <grounded code dir> judge --run-dir ... (judge_attribution.py's own arguments)"""

import dataclasses
import sys

sys.path.insert(0, sys.argv[1])

import judge_attribution  # noqa: E402
import scoring  # noqa: E402

_score_item = scoring.score_item


def _score_as_answerable(item, answer, output_tokens=None):
    return dataclasses.replace(_score_item(item, answer, output_tokens), answerable=True)


scoring.score_item = _score_as_answerable
judge_attribution.main(sys.argv[2:])
