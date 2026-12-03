"""Draw the replay prompts: single-turn user prompts from public instruction data at pinned revisions, downloaded
anonymously, whose replies by the base model itself (sample_replay.py) join a fine-tune's rows (mix_sft.py) so it keeps
the base model's general behaviour. Strata of the Tulu 3 SFT mixture's first user turns (chat, constrained writing, math
word problems, chain-of-thought reasoning), GSM8K train questions, and single-call tool prompts with their tools from
Hermes function calling; a prompt with a link or one that needs a tool or live data (tool prompts aside), one past about
1,500 tokens, and one that repeats, quotes or nearly duplicates an item of the general check or of its benchmarks are
left out. Writes --out and <out>.report.json.
  python competition/grounded/build_replay_prompts.py --general-items general_items.jsonl --out replay_prompts.jsonl"""

import argparse
import hashlib
import itertools
import json
import logging
import pathlib
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from build_general_items import BFCL_QUESTIONS, GSM8K, IFEVAL, MMLU, SEED, Source, draw, read_rows
from huggingface_hub import hf_hub_download
from jsonl import read_jsonl, write_jsonl
from similarity import cosine_matrix, tfidf_matrix

logger = logging.getLogger(__name__)

TULU = "allenai/tulu-3-sft-mixture"
TULU_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
GSM8K_TRAIN = Source(GSM8K.repo, GSM8K.revision, "main/train-00000-of-00001.parquet")
GSM8K_TRAIN_QUOTA = 150
# Apache-2.0; its single-turn file is one JSON array of conversations, each with its tools as JSON text.
HERMES = Source(
    "NousResearch/hermes-function-calling-v1",
    "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
    "func-calling-singleturn.json",
)
TOOL_QUOTA = 250
# About 1,500 tokens of English.
MAX_CHARACTERS = 6000
# Candidates drawn per stratum, as a multiple of its quota, so the overlap check can drop some and still fill it.
MARGIN = 2
# A candidate overlaps a reference whose TF-IDF cosine it reaches, or with which it shares a word 13-gram that at most
# TEMPLATE_DF references hold: one held more widely is a template's wording, such as an IFEval constraint, not an item.
SIMILAR_COSINE = 0.6
NGRAM = 13
TEMPLATE_DF = 3
_WORD_RE = re.compile(r"[a-z0-9]+")
_LINK_RE = re.compile(r"https?://|www\.", re.IGNORECASE)
# A prompt that asks for what the replay cannot give it: the web, live data, an attachment, running code or a tool. A
# word problem that states a current price, or a story of people browsing, asks for none.
_NEEDS_TOOLS_RE = re.compile(
    r"\b(?:(?:browse|search) (?:the )?(?:web|internet|online)|(?:google (?:it|this|that)|look (?:it |this |that )?up online)"
    r"|(?:what(?:'s| is| are)|check|find|tell me|give me) (?:the |today'?s )?(?:current|latest|live|real[- ]time) "
    r"(?:weather|prices?|news|stock prices?|exchange rates?|scores?)"
    r"|(?:attached|uploaded) (?:file|image|document|pdf|photo|picture|spreadsheet|csv)"
    r"|(?:run|execute) (?:this|the|my) (?:code|script|program) and (?:tell|show|give)"
    r"|(?:function|tool) call|(?:call|use) the (?:api|tool|browser))\b",
    re.IGNORECASE,
)
# FLAN v2's chain-of-thought prompts, which ask for the reasoning before the answer.
_CHAIN_OF_THOUGHT_RE = re.compile(
    r"step[- ]by[- ]step|stream of consciousness|let's think|reasoning|rationale|chain of thought", re.IGNORECASE
)


@dataclass(frozen=True)
class Stratum:
    """One stratum of the Tulu 3 SFT mixture: its quota, the shard and source subset its rows come from, and a pattern
    its first user turn must match (None: any)."""

    name: str
    quota: int
    shard: int
    subset: str
    pattern: re.Pattern[str] | None = None

    @property
    def source(self) -> Source:
        return Source(TULU, TULU_REVISION, f"data/train-{self.shard:05d}-of-00006.parquet")


# Permissively licensed subsets only (Apache-2.0 OASST1 and FLAN v2, ODC-BY Tulu 3 personas): the prompts ship with the
# training rows.
STRATA = (
    Stratum("chat", 300, 0, "ai2-adapt-dev/oasst1_converted"),
    Stratum("constrained_writing", 300, 4, "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980"),
    Stratum("math_word_problems", 200, 2, "allenai/tulu-3-sft-personas-math-grade"),
    Stratum("reasoning", 250, 0, "ai2-adapt-dev/flan_v2_converted", _CHAIN_OF_THOUGHT_RE),
)
QUOTAS = {stratum.name: stratum.quota for stratum in STRATA} | {
    "gsm8k_train": GSM8K_TRAIN_QUOTA,
    "tool_use": TOOL_QUOTA,
}


def read_tulu(source: Source, subsets: Sequence[str]) -> list[dict]:
    """The rows of a pinned Tulu 3 shard that belong to ``subsets``, downloaded without a token into the Hub cache."""
    path = hf_hub_download(source.repo, source.path, repo_type="dataset", revision=source.revision, token=False)
    table = pq.read_table(path, columns=["id", "messages", "source"], filters=[("source", "in", sorted(subsets))])
    return table.to_pylist()


def tulu_prompts(stratum: Stratum, rows: Sequence[dict]) -> list[dict]:
    """The stratum's prompt records in file order: each of its subset's rows' first user turn that its pattern
    matches."""
    records = []
    for row in rows:
        prompt = next((message["content"] for message in row["messages"] if message["role"] == "user"), None)
        if row["source"] != stratum.subset or prompt is None:
            continue
        if stratum.pattern is None or stratum.pattern.search(prompt):
            record = {"id": f"tulu-{row['id']}", "stratum": stratum.name, "prompt": prompt}
            records.append(record | {"source": stratum.source.locate(row["id"])})
    return records


def gsm8k_train_prompts(rows: Sequence[dict]) -> list[dict]:
    """Every GSM8K train question as a prompt record, as the dataset writes it."""
    return [
        {"id": f"gsm8k-train-{index:04d}", "stratum": "gsm8k_train", "prompt": row["question"]}
        | {"source": GSM8K_TRAIN.locate(index)}
        for index, row in enumerate(rows)
    ]


def read_hermes(source: Source) -> list[dict]:
    """The conversations of a pinned Hermes function-calling file, downloaded without a token into the Hub cache."""
    path = hf_hub_download(source.repo, source.path, repo_type="dataset", revision=source.revision, token=False)
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def tool_prompts(rows: Sequence[dict]) -> list[dict]:
    """The single-call Hermes conversations as tool prompt records in file order: the user turn with the conversation's
    tools (OpenAI function schemas, as a chat template takes them in tools=). A conversation whose reference reply makes
    no call or several, or that offers no tool, is skipped."""
    records = []
    for row in rows:
        turns = {turn["from"]: turn["value"] for turn in row["conversations"]}
        tools = json.loads(row["tools"])
        if turns.get("gpt", "").count("<tool_call>") == 1 and tools and "human" in turns:
            record = {"id": f"hermes-{row['id']}", "stratum": "tool_use", "prompt": turns["human"], "tools": tools}
            records.append(record | {"source": HERMES.locate(row["id"])})
    return records


def unusable(prompt: str, with_tools: bool = False) -> str | None:
    """Why a prompt cannot be replayed, or None: "empty", "too_long" (past MAX_CHARACTERS), "link" or "needs_tools";
    a prompt that comes ``with_tools`` may hold a link and ask for a tool, which its tools answer."""
    if not prompt.strip():
        return "empty"
    if len(prompt) > MAX_CHARACTERS:
        return "too_long"
    if with_tools:
        return None
    if _LINK_RE.search(prompt):
        return "link"
    return "needs_tools" if _NEEDS_TOOLS_RE.search(prompt) else None


def normalized(text: str) -> str:
    """Lowercased alphanumeric words, single-spaced: two texts that differ only in case, spacing or punctuation match."""
    return " ".join(_WORD_RE.findall(text.lower()))


def _ngrams(text: str) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    return {tuple(words[i : i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


def overlaps(candidates: Sequence[str], references: Sequence[str]) -> tuple[list[str | None], np.ndarray]:
    """Per candidate, the first way it overlaps a reference, or None: "exact" (the same words as one), "quotes" (it
    shares a word 13-gram with one, the 13-gram held by at most TEMPLATE_DF references) or "similar" (a TF-IDF cosine of
    at least SIMILAR_COSINE to one); and each candidate's highest cosine to any reference."""
    exact = {normalized(text) for text in references}
    held = Counter(gram for text in references for gram in _ngrams(text))
    specific = {gram for gram, count in held.items() if count <= TEMPLATE_DF}
    rows = tfidf_matrix([*references, *candidates])
    reference_rows, candidate_rows = rows[: len(references)], rows[len(references) :]
    highest = np.zeros(len(candidates))
    for start in range(0, len(candidates), 512):
        highest[start : start + 512] = cosine_matrix(candidate_rows[start : start + 512], reference_rows).max(axis=1)
    reasons = []
    for text, cosine in zip(candidates, highest, strict=True):
        if normalized(text) in exact:
            reasons.append("exact")
        elif _ngrams(text) & specific:
            reasons.append("quotes")
        else:
            reasons.append("similar" if cosine >= SIMILAR_COSINE else None)
    return reasons, highest


def build_prompts(
    pools: dict[str, list[dict]], references: Sequence[str], seed: int = SEED, quotas: dict[str, int] = QUOTAS
) -> tuple[list[dict], dict]:
    """The replay prompts and their report from each stratum's prompt records (``pools``): the usable ones, each text
    kept once across strata, drawn by seeded hash rank (MARGIN times the quota), then the quota of those that overlap no
    reference, interleaved stratum by stratum so a prefix holds each. Raises when a stratum cannot fill its quota."""
    seen: set[str] = set()
    candidates: dict[str, list[dict]] = {}
    report: dict[str, dict] = {}
    for name, records in pools.items():
        dropped: Counter = Counter()
        usable = []
        for record in records:
            reason = unusable(record["prompt"], "tools" in record)
            if reason is None and normalized(record["prompt"]) in seen:
                reason = "duplicate"
            if reason:
                dropped[reason] += 1
            else:
                seen.add(normalized(record["prompt"]))
                usable.append(record)
        candidates[name] = draw(usable, min(len(usable), MARGIN * quotas[name]), seed)
        report[name] = {"rows": len(records), "dropped": dict(dropped), "usable": len(usable)}
    drawn = [record for records in candidates.values() for record in records]
    reasons, highest = overlaps([record["prompt"] for record in drawn], references)
    verdicts = {record["id"]: (reason, cosine) for record, reason, cosine in zip(drawn, reasons, highest, strict=True)}
    strata = []
    for name, records in candidates.items():
        clean = [record for record in records if verdicts[record["id"]][0] is None]
        if len(clean) < quotas[name]:
            raise ValueError(
                f"{name}: {len(clean)} of {len(records)} candidates overlap no reference, under its quota"
            )
        strata.append(draw(clean, quotas[name], seed))
        report[name] |= {
            "candidates": len(records),
            "overlaps": dict(Counter(verdicts[record["id"]][0] for record in records if verdicts[record["id"]][0])),
            "kept": quotas[name],
            "highest_cosine_to_a_reference": round(float(max(verdicts[record["id"]][1] for record in strata[-1])), 3),
        }
    prompts = [record for group in itertools.zip_longest(*strata) for record in group if record is not None]
    kept = [verdicts[record["id"]][1] for record in prompts]
    report["overall"] = {"prompts": len(prompts), "highest_cosine_to_a_reference": round(float(max(kept)), 3)}
    return prompts, report


def benchmark_texts() -> list[str]:
    """Every item of the benchmarks the general check draws from, at its pinned revisions: GSM8K test questions, MMLU
    test questions with their options, IFEval prompts and BFCL simple questions."""
    return [
        *(row["question"] for row in read_rows(GSM8K)),
        *(row["question"] + "\n" + "\n".join(row["choices"]) for row in read_rows(MMLU)),
        *(row["prompt"] for row in read_rows(IFEVAL)),
        *(row["question"][0][0]["content"] for row in read_rows(BFCL_QUESTIONS)),
    ]


def most_similar(prompts: Sequence[dict], items: Sequence[dict], count: int = 5) -> list[dict]:
    """The ``count`` most similar (replay prompt, general-check item) pairs by TF-IDF cosine over just these texts."""
    rows = tfidf_matrix([*(item["prompt"] for item in items), *(record["prompt"] for record in prompts)])
    cosines = cosine_matrix(rows[len(items) :], rows[: len(items)])
    order = np.argsort(cosines, axis=None)[::-1][:count]
    pairs = (np.unravel_index(flat, cosines.shape) for flat in order)
    return [
        {"prompt": prompts[p]["id"], "item": items[i]["id"], "cosine": round(float(cosines[p, i]), 3)}
        for p, i in pairs
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--general-items", required=True, help="the general check's items (build_general_items.py)")
    parser.add_argument("--out", required=True, help="the replay prompts to write (JSONL)")
    parser.add_argument("--seed", type=int, default=SEED, help=f"the draws' seed (default {SEED})")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    items = read_jsonl(args.general_items)
    if not items:
        raise SystemExit(f"{args.general_items} holds no items")
    pools: dict[str, list[dict]] = {}
    for shard in sorted({stratum.shard for stratum in STRATA}):
        strata = [stratum for stratum in STRATA if stratum.shard == shard]
        rows = read_tulu(strata[0].source, [stratum.subset for stratum in strata])
        pools |= {stratum.name: tulu_prompts(stratum, rows) for stratum in strata}
    pools["gsm8k_train"] = gsm8k_train_prompts(read_rows(GSM8K_TRAIN))
    pools["tool_use"] = tool_prompts(read_hermes(HERMES))
    references = [item["prompt"] for item in items] + benchmark_texts()
    prompts, report = build_prompts(pools, references, args.seed)
    write_jsonl(args.out, prompts)
    report["overall"] |= {
        "references": len(references),
        "most_similar_general_items": most_similar(prompts, items),
        "sha256": hashlib.sha256(pathlib.Path(args.out).read_bytes()).hexdigest(),
    }
    pathlib.Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
