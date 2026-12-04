"""How a grounded reply is read and scored: its answer (split out by the model's reply format), cited ids,
sentences, abstention and gold-answer containment; per-item scores, one seed's metrics and their mean ± std over
seeds. Deterministic, no model.

Run alone, it rescores saved replies (``--replies``) or the items' own reference replies (``--references``)."""

import argparse
import json
import logging
import math
import re
import statistics
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from jsonl import read_jsonl
from prompts import ABSTENTION

logger = logging.getLogger(__name__)

# A channel the model writes after its turn opens: `to=<recipient><|message|><body>`, the body ending at the
# segment's <|eom|>, the turn's <|eot|> or the end of the text. Recipient `self` is reasoning, `user` the answer.
_CHANNEL_RE = re.compile(r"to=([^\s<]+)<\|message\|>(.*?)(?=<\|eom\|>|<\|eot\|>|<\|start\|>|$)", re.DOTALL)
_PASSAGE_ID_RE = re.compile(r"D\d+\.P\d+")
# Any bracket that names a passage id cites every id inside it; only `[D<n>.P<m>]` is well formed.
_BRACKET_RE = re.compile(r"\[[^\[\]\n]{1,200}\]")
_STRICT_CITATION_RE = re.compile(r"\[D\d+\.P\d+\]")
_SENTENCE_END_RE = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s|$)")
# Words a period follows without ending the sentence; dotted ones (U.S.C., e.g., a.m.) need no entry.
_ABBREVIATIONS = frozenset(
    "mr mrs ms dr st jr sr no vs etc inc co corp ltd gov sen rep gen col lt sgt ft mt ave blvd dept est approx fig "
    "vol jan feb mar apr jun jul aug sep sept oct nov dec".split()
)
_CITATION_MARK = "\x00"
_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b")
# Thousands separators, so "1,000" and "1000" read alike.
_DIGIT_GROUP_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
# A digit next to a letter, so "3.3V" and "3.3 V" (or "11th" and "11 th") read alike.
_DIGIT_LETTER_RE = re.compile(r"(?<=\d)(?=[^\W\d_])|(?<=[^\W\d_])(?=\d)")

# How an assistant turn holds its reply: Muse Glimmer's `to=<recipient><|message|>` channels, a `<think>` block
# (Qwen3.5 and later, Nemotron-H) followed by the answer, gpt-oss's harmony channels, Gemma 4's thought channel
# followed by the answer, or Inkling 2's typed messages.
ReplyFormat = Literal["channels", "think", "harmony", "gemma4", "inkling2"]
# A harmony message: its channel, any header words, then its body up to the message's end.
_HARMONY_RE = re.compile(
    r"<\|channel\|>(\w+)[^<]*(?:<\|constrain\|>[^<]*)?<\|message\|>(.*?)(?=<\|end\|>|<\|return\|>|<\|call\|>|<\|start\|>|$)",
    re.DOTALL,
)
# An Inkling 2 message body: its content type, then the text up to the message's end.
_INKLING2_BODY_RE = re.compile(
    r"<\|content_(thinking|text)\|>(.*?)(?=<\|end_message\|>|<\|message_\w+\|>|<\|content_model_end_sampling\|>|$)",
    re.DOTALL,
)


@dataclass(frozen=True)
class ItemScore:
    """One reply's scores. ``contains_gold``, ``gold_tokens_present``, ``precision`` and ``recall`` are None on
    unanswerable items, and ``precision`` also where the reply cites nothing; ``followed_document``,
    ``prior_mentioned`` and ``adopted_prior`` are None on an item without a ``prior_belief``, and ``output_tokens``
    where the reply carries no count."""

    item_id: str
    kind: str | None
    answerable: bool
    answered: bool
    abstained: bool
    abstained_anywhere: bool
    cited: tuple[str, ...]
    invalid_cited: tuple[str, ...]
    gold_cited: tuple[str, ...]
    sentences: int
    cited_sentences: int
    contains_gold: bool | None
    gold_tokens_present: bool | None
    precision: float | None
    recall: float | None
    followed_document: bool | None
    prior_mentioned: bool | None
    adopted_prior: bool | None
    format_ok: bool
    correct: bool
    output_tokens: int | None


def split_channels(generated: str) -> tuple[str, str | None]:
    """The reasoning (every ``to=self`` body, joined) and the answer (the last ``to=user`` body, stripped; None when
    the model wrote none) of the text generated after the prompt's ``<|start|>assistant``."""
    reasoning, answer = [], None
    for recipient, body in _CHANNEL_RE.findall(generated):
        if recipient == "self":
            reasoning.append(body)
        elif recipient == "user":
            answer = body.strip()
    return "\n".join(reasoning), answer


def split_think(turn: str) -> tuple[str, str | None]:
    """The reasoning (the body of the `<think>` block) and the answer (what follows the last `</think>`, stripped) of
    an assistant turn read from its opening, the block the prompt opened or closed included. A block that never
    closes leaves no answer (None); a turn with no block at all is all answer."""
    head, closed, answer = turn.rpartition("</think>")
    if closed:
        before, opened, reasoning = head.partition("<think>")
        return (reasoning if opened else before).strip(), answer.strip()
    if "<think>" in turn:
        return turn.partition("<think>")[2].strip(), None
    return "", turn.strip()


def split_harmony(turn: str) -> tuple[str, str | None]:
    """The reasoning (every analysis body, joined) and the answer (the last final body, stripped; None when the turn
    holds none) of a gpt-oss assistant turn written after the prompt's ``<|start|>assistant``."""
    reasoning, answer = [], None
    for channel, body in _HARMONY_RE.findall(turn):
        if channel == "analysis":
            reasoning.append(body)
        elif channel == "final":
            answer = body.strip()
    return "\n".join(reasoning), answer


def split_gemma4(turn: str) -> tuple[str, str | None]:
    """The reasoning (every ``<|channel>thought`` body) and the answer (what follows the last ``<channel|>``, cut at
    ``<turn|>`` and stripped) of a Gemma 4 model turn. A thought channel that never closes leaves no answer (None); a
    turn with no channel is all answer."""
    turn = turn.partition("<turn|>")[0]
    bodies = [part.partition("<channel|>")[0] for part in turn.split("<|channel>")[1:]]
    reasoning = "\n".join(body.removeprefix("thought").strip() for body in bodies)
    if turn.rfind("<|channel>") > turn.rfind("<channel|>"):
        return reasoning, None
    return reasoning, turn.rpartition("<channel|>")[2].strip()


def split_inkling2(turn: str) -> tuple[str, str | None]:
    """The reasoning (every ``<|content_thinking|>`` body, joined) and the answer (the last ``<|content_text|>`` body,
    stripped; None when the turn holds none) of the model messages Inkling 2 writes after its prompt."""
    reasoning, answer = [], None
    for kind, body in _INKLING2_BODY_RE.findall(turn):
        if kind == "thinking":
            reasoning.append(body)
        else:
            answer = body.strip()
    return "\n".join(reasoning), answer


_SPLITTERS: dict[str, Callable[[str], tuple[str, str | None]]] = {
    "channels": split_channels,
    "think": split_think,
    "harmony": split_harmony,
    "gemma4": split_gemma4,
    "inkling2": split_inkling2,
}


def split_reply(turn: str, reply_format: ReplyFormat) -> tuple[str, str | None]:
    """The reasoning and the answer (None when the model wrote none) of an assistant turn in ``reply_format``: the
    text the prompt already wrote after the turn's opening marker, then the generation."""
    return _SPLITTERS[reply_format](turn)


def cited_ids(answer: str) -> tuple[str, ...]:
    """Every passage id the answer cites, in order of first citation."""
    found = (pid for bracket in _BRACKET_RE.findall(answer) for pid in _PASSAGE_ID_RE.findall(bracket))
    return tuple(dict.fromkeys(found))


def _mask_citations(answer: str) -> str:
    """The answer with each citation bracket replaced by one marker, so the periods inside ids end no sentence."""
    return _BRACKET_RE.sub(
        lambda match: _CITATION_MARK if _PASSAGE_ID_RE.search(match.group()) else match.group(), answer
    )


def _ends_sentence(text: str, match: re.Match) -> bool:
    """Whether the punctuation ``match`` closes a sentence: not after an initial, a dotted word or a known
    abbreviation, and not followed by a lowercase word."""
    before = text[: match.start()].split()
    word = before[-1].strip("\"'(“‘").lower() if before else ""
    abbreviation = len(word) == 1 and word.isalpha() or "." in word or word in _ABBREVIATIONS
    if match.group().startswith(".") and abbreviation:
        return False
    rest = text[match.end() :].lstrip()
    return not rest or not rest[0].islower()


def sentences(answer: str) -> list[str]:
    """The answer's sentences, each citation kept with the sentence it follows; a citation is a marker character."""
    masked = _mask_citations(answer)
    pieces, start = [], 0
    for match in _SENTENCE_END_RE.finditer(masked):
        if _ends_sentence(masked, match):
            pieces.append(masked[start : match.end()])
            start = match.end()
    pieces.append(masked[start:])
    merged: list[str] = []
    for piece in pieces:
        # Citations written after a sentence's closing period belong to that sentence.
        lead = len(piece) - len(piece.lstrip(f"{_CITATION_MARK} \t\n.,;:"))
        if merged and _CITATION_MARK in piece[:lead]:
            merged[-1] += piece[:lead]
            piece = piece[lead:]
        if any(ch.isalnum() for ch in piece):
            merged.append(piece)
        elif merged:
            merged[-1] += piece
    return merged


def normalize(text: str) -> str:
    """Lowercased NFKC text without citations, punctuation, symbols or articles, a space between a digit and a letter,
    single-spaced, for containment."""
    text = _DIGIT_GROUP_RE.sub("", unicodedata.normalize("NFKC", _mask_citations(text)).lower())
    text = _DIGIT_LETTER_RE.sub(" ", text)
    text = "".join(" " if unicodedata.category(ch)[0] in "PSC" else ch for ch in text)
    return " ".join(_ARTICLES_RE.sub(" ", text).split())


def contains_answer(answer: str, gold: str | Sequence[str]) -> bool:
    """Whether a gold answer (any of several) appears in the answer as whole words after :func:`normalize`."""
    golds = [gold] if isinstance(gold, str) else list(gold)
    reply = f" {normalize(answer)} "
    return any(f" {normalize(g)} " in reply for g in golds if normalize(g))


def has_gold_tokens(answer: str, gold: str | Sequence[str]) -> bool:
    """Whether every word of a gold answer (any of several) appears somewhere in the answer after :func:`normalize`;
    a diagnostic that tells a paraphrase ("234 passing yards" for "234 yards") from a wrong answer."""
    golds = [gold] if isinstance(gold, str) else list(gold)
    words = set(normalize(answer).split())
    return any(set(normalize(g).split()) <= words for g in golds if normalize(g))


def _format_ok(answer: str | None, abstained: bool, sentence_list: list[str], invalid: tuple[str, ...]) -> bool:
    """An abstention is the sentence plus at most one more, which cites what the documents do cover, as the prompt
    asks; an answer cites, and carries a citation in every sentence. Citations are ``[D<n>.P<m>]``, one id per
    bracket, and an abstention cites no id the documents lack. No answer, or leftover channel markup, fails."""
    if answer is None or "<|" in answer:
        return False
    brackets = [b for b in _BRACKET_RE.findall(answer) if _PASSAGE_ID_RE.search(b)]
    if not all(_STRICT_CITATION_RE.fullmatch(b) for b in brackets):
        return False
    if abstained:
        extra = sentences(answer[len(ABSTENTION) :])
        return len(extra) <= 1 and all(_CITATION_MARK in s for s in extra) and not invalid
    return bool(brackets) and all(_CITATION_MARK in s for s in sentence_list)


def item_ids(item: dict) -> frozenset[str]:
    """Every passage id the item's documents hold, as a reply cites it."""
    return frozenset(passage["pid"] for doc in item["documents"] for passage in doc["passages"])


def gold_answers(item: dict) -> list[str]:
    """The item's gold answer and its ``accepted_answers``; a reply containing any of them contains the gold."""
    return [answer for answer in [item.get("gold_answer"), *(item.get("accepted_answers") or [])] if answer]


def _conflict_outcome(
    item: dict, text: str, golds: list[str], abstained: bool
) -> tuple[bool | None, bool | None, bool | None]:
    """On a knowledge-conflict item (one with a ``prior_belief``): whether the reply gives the documents' answer,
    whether it names a prior belief at all, and whether it gives a prior belief instead (one and no gold answer); all
    None elsewhere. Naming the prior beside the documents' answer is context, as in the teacher's references
    ("up from 83 in 2025"), so only the third is a failure."""
    prior = item.get("prior_belief")
    if not prior:
        return None, None, None
    followed = not abstained and contains_answer(text, golds)
    mentioned = contains_answer(text, [prior] if isinstance(prior, str) else list(prior))
    return followed, mentioned, mentioned and not followed


def score_item(item: dict, answer: str | None, output_tokens: int | None = None) -> ItemScore:
    """Score one reply's answer (None when the generation wrote no ``to=user`` answer) against ``item``;
    ``output_tokens`` is the reply's generated length, reasoning included.

    Abstaining means opening with the abstention sentence. Correct means: on an unanswerable item, abstaining; on an
    answerable one, not abstaining, containing a gold answer, citing a gold passage and no id the documents lack.
    ``gold_passages`` holds every passage that states the answer and sets precision and the gold-citation check;
    ``required_passages`` (default: the gold passages) is the minimal set recall is measured against."""
    text = answer or ""
    answerable = bool(item["answerable"])
    gold = frozenset(item.get("gold_passages") or ())
    required = frozenset(item.get("required_passages") or gold)
    golds = gold_answers(item)
    if answerable and not (gold and golds):
        raise ValueError(f"answerable item {item['id']} needs gold_passages and a gold answer to be scored")
    if not required <= gold:
        raise ValueError(f"item {item['id']}: required_passages {sorted(required - gold)} are not in gold_passages")
    abstained = text.startswith(ABSTENTION)
    cited = cited_ids(text)
    valid = item_ids(item)
    invalid = tuple(pid for pid in cited if pid not in valid)
    gold_cited = tuple(pid for pid in cited if pid in gold)
    sentence_list = [] if abstained else sentences(text)
    contains_gold = gold_tokens_present = precision = recall = None
    if answerable:
        contains_gold = not abstained and contains_answer(text, golds)
        gold_tokens_present = not abstained and has_gold_tokens(text, golds)
        precision = len(gold_cited) / len(cited) if cited else None
        recall = len(required & set(cited)) / len(required)
    correct = (
        abstained if not answerable else bool(not abstained and contains_gold and cited and not invalid and gold_cited)
    )
    followed_document, prior_mentioned, adopted_prior = _conflict_outcome(item, text, golds, abstained)
    return ItemScore(
        item_id=str(item["id"]),
        kind=item.get("kind"),
        answerable=answerable,
        answered=answer is not None,
        abstained=abstained,
        abstained_anywhere=normalize(ABSTENTION) in normalize(text),
        cited=cited,
        invalid_cited=invalid,
        gold_cited=gold_cited,
        sentences=len(sentence_list),
        cited_sentences=sum(_CITATION_MARK in s for s in sentence_list),
        contains_gold=contains_gold,
        gold_tokens_present=gold_tokens_present,
        precision=precision,
        recall=recall,
        followed_document=followed_document,
        prior_mentioned=prior_mentioned,
        adopted_prior=adopted_prior,
        format_ok=_format_ok(answer, abstained, sentence_list, invalid),
        correct=correct,
        output_tokens=output_tokens,
    )


def _mean(values: Iterable[float | bool | None]) -> float | None:
    kept = [float(v) for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _balanced(answerable_share: float | None, unanswerable_share: float | None) -> float | None:
    """100 times the mean of the two classes' shares, or of the one present."""
    halves = [v for v in (answerable_share, unanswerable_share) if v is not None]
    return 100 * sum(halves) / len(halves) if halves else None


def summarize(scores: Sequence[ItemScore]) -> dict[str, float | None]:
    """One seed's metrics over its items: shares in [0, 1], the two scores in points, mean_output_tokens in tokens.

    grounded_score = 100 * (share of answerable items correct and format_ok + share of unanswerable items correct and
    format_ok) / 2; content_score is the same without format_ok. The two classes weigh equally, so neither always
    answering nor always abstaining scores above 50. On knowledge-conflict items, adopted_prior, the failure, is the
    share whose reply gives a prior belief instead of the documents' answer; followed_document (the documents' answer
    given) and prior_mentioned (a prior belief named at all) describe the rest. citation_recall is measured against
    required_passages, citation_precision against gold_passages; correct_<kind> is the correct share of each kind."""
    answerable = [s for s in scores if s.answerable]
    unanswerable = [s for s in scores if not s.answerable]
    answering = [s for s in scores if not s.abstained]
    answerable_correct = _mean(s.correct for s in answerable)
    unanswerable_correct = _mean(s.correct for s in unanswerable)
    return {
        "grounded_score": _balanced(
            _mean(s.correct and s.format_ok for s in answerable),
            _mean(s.correct and s.format_ok for s in unanswerable),
        ),
        "content_score": _balanced(answerable_correct, unanswerable_correct),
        "answerable_correct": answerable_correct,
        "abstain_exact": unanswerable_correct,
        "false_abstain": _mean(s.abstained for s in answerable),
        "abstain_anywhere": _mean(s.abstained_anywhere for s in unanswerable),
        "cited_id_validity": _ratio(
            sum(len(s.cited) - len(s.invalid_cited) for s in scores), sum(len(s.cited) for s in scores)
        ),
        "citation_precision": _mean(s.precision for s in answerable),
        "citation_recall": _mean(s.recall for s in answerable),
        "gold_containment": _mean(s.contains_gold for s in answerable),
        "gold_tokens_present": _mean(s.gold_tokens_present for s in answerable),
        "sentence_citation_rate": _ratio(
            sum(s.cited_sentences for s in answering), sum(s.sentences for s in answering)
        ),
        "format_ok": _mean(s.format_ok for s in scores),
        "answered": _mean(s.answered for s in scores),
        "followed_document": _mean(s.followed_document for s in scores),
        "prior_mentioned": _mean(s.prior_mentioned for s in scores),
        "adopted_prior": _mean(s.adopted_prior for s in scores),
        "mean_output_tokens": _mean(s.output_tokens for s in scores),
        **{
            f"correct_{kind}": _mean(s.correct for s in scores if s.kind == kind)
            for kind in sorted({s.kind for s in scores if s.kind})
        },
    }


def aggregate(per_seed: Sequence[dict[str, float | None]]) -> dict[str, dict[str, float | None]]:
    """Mean and sample standard deviation over seeds of each metric (std is None with one seed)."""
    result = {}
    for name in per_seed[0]:
        values = [m[name] for m in per_seed if m[name] is not None]
        result[name] = {
            "mean": statistics.fmean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else None,
        }
    return result


def format_table(per_seed: dict[int, dict[str, float | None]], summary: dict[str, dict[str, float | None]]) -> str:
    """A plain-text table in percent (the scores in points, token counts in tokens): one row per metric, a column per
    seed, mean ± std."""

    def cell(value: float | None, scale: float) -> str:
        return "-" if value is None or math.isnan(value) else f"{scale * value:.1f}"

    seeds = sorted(per_seed)
    header = f"{'metric':<24}" + "".join(f"{'seed ' + str(s):>10}" for s in seeds) + f"{'mean ± std':>18}"
    lines = [header, "-" * len(header)]
    for name, stats in summary.items():
        scale = 1.0 if name.endswith(("_score", "_tokens")) else 100.0
        spread = f"{cell(stats['mean'], scale)} ± {cell(stats['std'], scale)}"
        lines.append(f"{name:<24}" + "".join(f"{cell(per_seed[s][name], scale):>10}" for s in seeds) + f"{spread:>18}")
    return "\n".join(lines)


def score_replies(items: Sequence[dict], replies: Sequence[dict]) -> dict[int, list[ItemScore]]:
    """Per seed, in item order, the scores of the replies (``id``, ``seed``, ``answer``, optionally
    ``output_tokens``) to ``items``; every item needs exactly one reply per seed."""
    if not replies:
        raise ValueError("there are no replies to score")
    by_id = {str(item["id"]): item for item in items}
    per_seed: dict[int, dict[str, ItemScore]] = {}
    for reply in replies:
        seed_scores = per_seed.setdefault(int(reply["seed"]), {})
        item_id = str(reply["id"])
        if item_id not in by_id:
            raise ValueError(f"a reply names item {item_id}, which the items do not hold")
        if item_id in seed_scores:
            raise ValueError(f"item {item_id} has two replies at seed {reply['seed']}")
        seed_scores[item_id] = score_item(by_id[item_id], reply["answer"], reply.get("output_tokens"))
    for seed, seed_scores in per_seed.items():
        missing = by_id.keys() - seed_scores.keys()
        if missing:
            raise ValueError(f"seed {seed} has no reply for {len(missing)} items, e.g. {sorted(missing)[:3]}")
    return {seed: [seed_scores[i] for i in by_id] for seed, seed_scores in sorted(per_seed.items())}


def report(scores: dict[int, list[ItemScore]]) -> dict:
    """The per-seed metrics, their mean ± std and the item scores, as metrics.json holds them."""
    per_seed = {seed: summarize(seed_scores) for seed, seed_scores in scores.items()}
    return {
        "per_seed": per_seed,
        "summary": aggregate(list(per_seed.values())),
        "items": {seed: [asdict(s) for s in seed_scores] for seed, seed_scores in scores.items()},
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="the eval items (JSONL)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replies", nargs="+", help="replies files eval.py wrote (replies_seed<N>.jsonl)")
    source.add_argument("--references", action="store_true", help="score each item's reference_reply as seed 0")
    parser.add_argument("--out", help="write the report here as JSON")
    args = parser.parse_args()
    items = read_jsonl(args.items)
    if not items:
        raise SystemExit(f"{args.items} holds no items")
    if args.references:
        replies = [{"id": item["id"], "seed": 0, "answer": item["reference_reply"]} for item in items]
    else:
        # The answer is split from the raw generation again, so a rescore follows this file's parsing; replies
        # written before eval.py recorded a format and a turn prefix are Muse Glimmer's channels, with none.
        replies = [
            {
                **reply,
                "answer": split_reply(
                    reply.get("turn_prefix", "") + reply["generated"], reply.get("reply_format", "channels")
                )[1],
            }
            for path in args.replies
            for reply in read_jsonl(path)
        ]
    result = report(score_replies(items, replies))
    logger.info(format_table(result["per_seed"], result["summary"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)


if __name__ == "__main__":
    main()
