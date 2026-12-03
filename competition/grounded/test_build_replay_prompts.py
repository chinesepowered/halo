"""The replay prompt draw on fixture rows, with no network: which prompts a replay may hold, the overlap check against
the general check's items, and a seeded draw that fills each stratum's quota:
python -m pytest competition/grounded/test_build_replay_prompts.py"""

import json

import pytest
from build_replay_prompts import (
    MAX_CHARACTERS,
    STRATA,
    TEMPLATE_DF,
    build_prompts,
    gsm8k_train_prompts,
    overlaps,
    tool_prompts,
    tulu_prompts,
    unusable,
)
from jsonl import write_jsonl

WORDS = (
    "harbor lantern quartz meadow violin glacier pepper saddle comet orchard tunnel walnut falcon ribbon canyon "
    "marble ferry tulip anchor blizzard cactus dolphin ember fjord gravel hammock iris jasmine kettle lagoon"
).split()
REFERENCES = [
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips "
    "did Natalia sell altogether in April and May?",
    *(
        f"{task} Your entire response should be in English, and in all lowercase letters. No capital letters are "
        "allowed."
        for task in (
            "Write a poem about the ocean.",
            "Write a limerick about a cat.",
            "Describe a rainy city.",
            "Summarize a famous battle.",
        )
    ),
]


def _prompt(stratum: str, index: int) -> str:
    a, b, c = (WORDS[(index * k + len(stratum)) % len(WORDS)] for k in (1, 7, 13))
    return f"Tell me a short {stratum.replace('_', ' ')} story with a {a}, a {b} and a {c}, number {index}."


def _pools(sizes: dict[str, int]) -> dict[str, list[dict]]:
    return {
        name: [{"id": f"{name}-{i}", "stratum": name, "prompt": _prompt(name, i)} for i in range(size)]
        for name, size in sizes.items()
    }


@pytest.mark.parametrize(
    ("prompt", "reason"),
    [
        ("Name three primes.", None),
        ("   ", "empty"),
        ("x" * (MAX_CHARACTERS + 1), "too_long"),
        ("Summarize https://example.com/post for me.", "link"),
        ("Search the web for the newest phone reviews.", "needs_tools"),
        ("What is the current price of gold?", "needs_tools"),
        ("Summarize the attached PDF in three bullets.", "needs_tools"),
        ("Run this code and tell me what it prints.", "needs_tools"),
        ("Look it up online: who won the match?", "needs_tools"),
        # A word problem that states a price, and a story of people browsing, need nothing.
        ("The current price of a book is $12. How much do 3 books cost?", None),
        ("A group of people browsing fruit at a market. Can we conclude they are outside?", None),
        ("Create a JSON of the following video game character's backstory.", None),
    ],
)
def test_unusable(prompt, reason):
    assert unusable(prompt) == reason


def test_a_prompt_with_tools_may_hold_a_link_and_ask_for_a_tool():
    prompt = "Use the API to list the users of https://example.com/team."
    assert unusable(prompt) == "link" and unusable(prompt, with_tools=True) is None
    assert unusable("x" * (MAX_CHARACTERS + 1), with_tools=True) == "too_long"


def test_tool_prompts_take_single_call_conversations_with_their_tools():
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]

    def row(index: int, calls: int, offered: list[dict]) -> dict:
        reply = '<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>\n' * calls
        turns = [
            {"from": "system", "value": "S"},
            {"from": "human", "value": f"Ask {index}"},
            {"from": "gpt", "value": reply},
        ]
        return {"id": f"r{index}", "tools": json.dumps(offered), "conversations": turns}

    # Two calls, no call and no tool offered are left out.
    records = tool_prompts([row(0, 1, tools), row(1, 2, tools), row(2, 0, tools), row(3, 1, [])])
    assert records == [
        {
            "id": "hermes-r0",
            "stratum": "tool_use",
            "prompt": "Ask 0",
            "tools": tools,
            "source": "NousResearch/hermes-function-calling-v1@dae3e1d28cfbcf4b915c04ea1e072030529b4bda/"
            "func-calling-singleturn.json#r0",
        }
    ]


def test_a_stratum_takes_the_first_user_turn_of_its_subset_that_its_pattern_matches():
    stratum = next(s for s in STRATA if s.pattern is not None)
    rows = [
        {
            "id": "a",
            "source": stratum.subset,
            "messages": [{"role": "user", "content": "Let's think step by step: 2+2?"}],
        },
        {"id": "b", "source": stratum.subset, "messages": [{"role": "user", "content": "Translate 'cat' to French."}]},
        {"id": "c", "source": "another/subset", "messages": [{"role": "user", "content": "Let's think: 3+3?"}]},
        {
            "id": "d",
            "source": stratum.subset,
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Give the rationale, then the answer: is ice cold?"},
                {"role": "assistant", "content": "Yes."},
                {"role": "user", "content": "And fire?"},
            ],
        },
    ]
    records = tulu_prompts(stratum, rows)
    assert [record["prompt"] for record in records] == [
        "Let's think step by step: 2+2?",
        "Give the rationale, then the answer: is ice cold?",
    ]
    assert records[0]["id"] == "tulu-a" and records[0]["stratum"] == stratum.name
    assert records[0]["source"].endswith(f"{stratum.source.path}#a")


def test_gsm8k_train_questions_become_records_as_written():
    (record,) = gsm8k_train_prompts([{"question": "How many?", "answer": "#### 3"}])
    assert record == {
        "id": "gsm8k-train-0000",
        "stratum": "gsm8k_train",
        "prompt": "How many?",
        "source": "openai/gsm8k@740312add88f781978c0658806c59bc2815b9866/main/train-00000-of-00001.parquet#0",
    }


def test_overlaps_name_repeats_quotes_and_near_duplicates_but_not_shared_templates():
    question = REFERENCES[0]
    candidates = [
        question.upper().replace("?", " ?!"),  # the same words
        f"Here is a puzzle for you. {question[:110]} ... and then what?",  # quotes a 13-gram of one item
        " ".join(reversed(question.split())),  # the same words in another order: no 13-gram, cosine 1
        "Write a haiku about snow falling on a quiet mountain village at dawn while the bakers light their ovens. "
        "Your entire response should be in English, and in all lowercase letters. No capital letters are allowed.",
        "Plan a three-day trip to Lisbon with a budget.",
    ]
    reasons, highest = overlaps(candidates, REFERENCES)
    assert reasons == ["exact", "quotes", "similar", None, None]
    assert highest[2] == pytest.approx(1.0) and highest[4] < 0.2
    # The lowercase constraint, longer than a 13-gram, is the wording of four items, more than TEMPLATE_DF: a
    # template, not an item.
    assert sum("all lowercase letters" in text for text in REFERENCES) > TEMPLATE_DF


def test_the_draw_is_seeded_interleaved_and_fills_each_quota(tmp_path):
    pools, quotas = _pools({"chat": 30, "math": 20}), {"chat": 6, "math": 4}
    prompts, report = build_prompts(pools, REFERENCES, seed=0, quotas=quotas)
    again, _ = build_prompts(_pools({"chat": 30, "math": 20}), REFERENCES, seed=0, quotas=quotas)
    write_jsonl(tmp_path / "a.jsonl", prompts)
    write_jsonl(tmp_path / "b.jsonl", again)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert [record["stratum"] for record in prompts] == ["chat", "math"] * 4 + ["chat"] * 2
    assert len({record["id"] for record in prompts}) == 10
    assert report["chat"]["candidates"] == 12 and report["math"]["kept"] == 4
    other, _ = build_prompts(_pools({"chat": 30, "math": 20}), REFERENCES, seed=1, quotas=quotas)
    assert [record["id"] for record in other] != [record["id"] for record in prompts]


def test_tool_prompts_keep_their_tools_through_the_draw():
    pools = _pools({"chat": 6, "tool_use": 6})
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}]
    for index, record in enumerate(pools["tool_use"]):
        record |= {"tools": tools, "prompt": f"Call f for https://example.com/{index} and {record['prompt']}"}
    prompts, report = build_prompts(pools, REFERENCES, seed=0, quotas={"chat": 3, "tool_use": 3})
    drawn = [record for record in prompts if record["stratum"] == "tool_use"]
    assert len(drawn) == 3 and all(record["tools"] == tools for record in drawn)
    assert report["tool_use"]["dropped"] == {} and report["chat"]["dropped"] == {}


def test_repeats_unusable_and_overlapping_prompts_are_never_drawn():
    pools = _pools({"chat": 10, "math": 10})
    pools["chat"][0]["prompt"] = REFERENCES[0].lower()  # an item of the benchmarks
    pools["chat"][1]["prompt"] = "Look it up online: who won?"  # needs a tool
    pools["math"][2]["prompt"] = pools["chat"][3]["prompt"]  # a repeat of another stratum's prompt
    prompts, report = build_prompts(pools, REFERENCES, seed=0, quotas={"chat": 5, "math": 5})
    kept = {record["id"] for record in prompts}
    assert not kept & {"chat-0", "chat-1", "math-2"}
    assert report["chat"]["dropped"] == {"needs_tools": 1} and report["math"]["dropped"] == {"duplicate": 1}
    assert report["chat"]["overlaps"] == {"exact": 1}
    assert report["overall"]["highest_cosine_to_a_reference"] < 0.6


def test_a_stratum_short_of_clean_candidates_stops_the_build():
    pools = _pools({"chat": 4})
    for record, reference in zip(pools["chat"], REFERENCES, strict=False):
        record["prompt"] = reference
    with pytest.raises(ValueError, match="chat: 0 of 4 candidates overlap no reference"):
        build_prompts(pools, REFERENCES, seed=0, quotas={"chat": 2})
