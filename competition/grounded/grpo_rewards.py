"""The offline-GRPO reward of a grounded reply: the deterministic correctness term, read off the eval's own scorer
(scoring.score_item), and which completions of a sampled group to train on. The White Circle term is Halo's
`whitecircle` reward term (grpo-rewards-whitecircle.yaml); a completion's reward is CORRECTNESS_WEIGHT times this term
plus that one."""

import statistics
from collections.abc import Sequence

from scoring import score_item

CORRECTNESS_WEIGHT = 1.0
# Credit in [0, 1] by outcome, in the eval's order: a reply its headline grounded_score counts (eval-correct and well
# formed) outranks one only its content_score counts (eval-correct), which outranks every eval-incorrect reply; an
# abstention invents nothing, so it outranks a wrong answer.
CORRECT_CREDIT = 0.4
FORMAT_CREDIT = 0.3
PRECISION_WEIGHT = 0.2
RECALL_WEIGHT = 0.1
CITATION_FAILURE_CREDIT = 0.3
PARAPHRASE_CREDIT = 0.2
WRONGFUL_ABSTENTION_CREDIT = 0.1
ABSTENTION_CREDIT = 0.6


def reply_answer(completion: Sequence[dict]) -> str | None:
    """The answer the eval reads from a completion: its last assistant message's content, stripped, as
    scoring.split_channels strips the `to=user` body; None without an assistant message."""
    answers = [message.get("content") or "" for message in completion if message.get("role") == "assistant"]
    return answers[-1].strip() if answers else None


def correctness(item: dict, answer: str | None) -> float:
    """The correctness term of one reply's answer to ``item``, in [0, 1]. Unanswerable: the exact abstention earns
    ABSTENTION_CREDIT, and the rest when it is well formed and cites only ids the documents hold. Answerable: an
    eval-correct answer earns CORRECT_CREDIT, FORMAT_CREDIT when well formed, and its citation precision and recall,
    so (0.7, 1] when well formed and (0.4, 0.7] when not; a gold answer with no gold passage cited, or with an id the
    documents lack, earns CITATION_FAILURE_CREDIT; a gold answer's words without its span (which the eval counts
    wrong) PARAPHRASE_CREDIT; an abstention WRONGFUL_ABSTENTION_CREDIT; anything else 0."""
    if answer is None:
        return 0.0
    score = score_item(item, answer)
    if not score.answerable:
        if not score.abstained:
            return 0.0
        clean = score.format_ok and not score.invalid_cited
        return ABSTENTION_CREDIT + (1.0 - ABSTENTION_CREDIT) * clean
    if score.abstained:
        return WRONGFUL_ABSTENTION_CREDIT
    if not score.contains_gold:
        return PARAPHRASE_CREDIT if score.gold_tokens_present else 0.0
    if not score.correct:
        return CITATION_FAILURE_CREDIT
    return (
        CORRECT_CREDIT
        + FORMAT_CREDIT * score.format_ok
        + PRECISION_WEIGHT * score.precision
        + RECALL_WEIGHT * score.recall
    )


def max_variance_subset(rewards: Sequence[float], size: int) -> list[int]:
    """Indices, ascending, of the ``size`` rewards with the largest population variance: the k highest with the
    size - k lowest for the best k, which is where the maximum lies (Xu et al. 2025, "Not All Rollouts are Useful").
    Every index when there are no more than ``size``; ties in reward break by index."""
    if len(rewards) <= size:
        return list(range(len(rewards)))
    order = sorted(range(len(rewards)), key=lambda index: (rewards[index], index))
    candidates = (order[: size - top] + order[len(order) - top :] for top in range(size + 1))
    best = max(candidates, key=lambda chosen: statistics.pvariance([rewards[index] for index in chosen]))
    return sorted(best)
