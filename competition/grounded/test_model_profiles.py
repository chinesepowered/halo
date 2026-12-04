"""Each model profile's renders and its agreement with its SFT recipe, with a tokenizer built in memory (the templates
render text alone); the test that compares a pinned template with its release's skips when that is neither cached nor
downloadable: python -m pytest competition/grounded/test_model_profiles.py"""

import pathlib

import dataclasses

import general_check
import model_profiles
import pytest
import yaml
from build_sft import build_rows
from huggingface_hub import hf_hub_download
from model_profiles import (
    GEMMA4_26B_A4B,
    GLIMMER,
    GPT_OSS_20B,
    INKLING2_MINI,
    MINISTRAL_3_8B,
    NEMOTRON_3_5_LIGHTNING,
    PROFILES,
    QWEN3_5_4B,
    QWEN3_8_27B,
    ROOT,
    load_tokenizer,
    prompt_token_ids,
    require_profile,
)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

QWEN = [profile for profile in PROFILES.values() if profile.hub_id.startswith("Qwen/")]
# The template Halo's Gemma 4 recipes render with; the profile's copy differs only where a turn's reasoning closes.
HALO_GEMMA4 = dataclasses.replace(GEMMA4_26B_A4B, chat_template="jinja-templates/gemma4/gemma4-reasoning-effort.jinja")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "area",
            "description": "The area of a square.",
            "parameters": {"type": "object", "properties": {"side": {"type": "integer"}}, "required": ["side"]},
        },
    }
]


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def _item() -> dict:
    passages = [{"pid": "D1.P1", "text": "The council adopted the budget."}]
    return {
        "id": "i1",
        "documents": [{"title": "Budget", "published": "2026-11-25", "passages": passages}],
        "question": "What did the council adopt?",
        "reference_reply": "The council adopted the budget [D1.P1].",
    }


@pytest.mark.parametrize("profile", [p for p in PROFILES.values() if p.recipe], ids=lambda p: p.hub_id)
def test_a_profile_with_a_recipe_agrees_with_it(profile):
    recipe = yaml.safe_load((ROOT / profile.recipe).read_text(encoding="utf-8"))
    assert recipe["model_name_or_path"] == profile.hub_id
    assert recipe["model_revision"] == profile.revision
    assert recipe.get("chat_template") == profile.chat_template
    assert recipe["assistant_message_template"] == profile.assistant_marker
    # A row level reaches the template only through the recipe's reasoning_effort_field.
    assert (recipe.get("reasoning_effort_field") == "reasoning_effort") == (profile.reasoning_effort is not None)


# A profile on the model's own template needs its tokenizer files to render, so only the pinned templates run here.
@pytest.mark.parametrize("profile", [p for p in PROFILES.values() if p.chat_template], ids=lambda p: p.hub_id)
def test_every_row_render_opens_with_its_eval_prompt(profile):
    tokenizer, item = _tokenizer(), _item()
    prompt = profile.render_prompt(tokenizer, item)
    row = profile.render_row(tokenizer, build_rows([item], profile)[0])
    assert row.startswith(prompt)
    assert item["reference_reply"] in row[len(prompt) :]


@pytest.mark.parametrize("profile", QWEN, ids=lambda p: p.hub_id)
def test_qwen_pins_thinking_off_with_no_level_line(profile):
    prompt = profile.render_prompt(_tokenizer(), _item())
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "Reasoning effort" not in prompt
    assert profile.split_turn(prompt, "The council adopted the budget [D1.P1].") == (
        "<think>\n\n</think>\n\n",
        "",
        "The council adopted the budget [D1.P1].",
    )


@pytest.mark.parametrize("profile", [QWEN3_5_4B, QWEN3_8_27B], ids=lambda p: p.hub_id)
def test_thinking_on_at_low_is_an_analysis_render(profile):
    prompt = profile.render_prompt(_tokenizer(), _item(), template_kwargs={"reasoning_effort": "low"})
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert "Reasoning effort" in prompt
    assert profile.split_turn(prompt, "check D1\n</think>\n\nIt adopted the budget [D1.P1].")[2] == (
        "It adopted the budget [D1.P1]."
    )
    assert profile.split_turn(prompt, "still thinking")[2] is None


def test_qwen3_8_rows_carry_the_level_its_template_states_no_line_for():
    row = build_rows([_item()], QWEN3_8_27B)[0]
    assert row["reasoning_effort"] == "medium"
    assert "Reasoning effort" not in QWEN3_8_27B.render_row(_tokenizer(), row)
    assert "reasoning_effort" not in build_rows([_item()], QWEN3_5_4B)[0]


def test_glimmer_prompt_ends_on_its_marker_with_nothing_written():
    prompt = GLIMMER.render_prompt(_tokenizer(), _item())
    assert prompt.endswith(GLIMMER.assistant_marker)
    assert GLIMMER.split_turn(prompt, " to=user<|message|>A [D1.P1].<|eot|>") == ("", "", "A [D1.P1].")
    assert build_rows([_item()], GLIMMER)[0].keys() == {"messages"}


def test_gpt_oss_states_low_reasoning_in_harmony_with_the_date_pinned():
    tokenizer, item = _tokenizer(), _item()
    prompt = GPT_OSS_20B.render_prompt(tokenizer, item)
    assert prompt.startswith("<|start|>system<|message|>You are ChatGPT")
    assert "Current date: 2026-12-10\n\nReasoning: low\n\n" in prompt
    assert "<|start|>developer<|message|># Instructions\n\nYou answer questions" in prompt
    assert "Reasoning strength" not in prompt
    assert prompt.endswith("<|end|><|start|>assistant")
    row = GPT_OSS_20B.render_row(tokenizer, build_rows([item], GPT_OSS_20B)[0])
    assert row[len(prompt) :] == (
        "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
        "The council adopted the budget [D1.P1].<|return|>"
    )
    generated = (
        "<|channel|>analysis<|message|>D1.P1.<|end|><|start|>assistant<|channel|>final<|message|>It did [D1.P1]."
    )
    assert GPT_OSS_20B.split_turn(prompt, generated) == ("", "D1.P1.", "It did [D1.P1].")


def test_gemma4_thinks_at_low_and_its_rows_answer_at_once():
    tokenizer, item = _tokenizer(), _item()
    prompt = GEMMA4_26B_A4B.render_prompt(tokenizer, item)
    assert prompt.startswith("<|turn>system\n<|think|>\nYou answer questions")
    assert "Reasoning effort: low." in prompt
    assert prompt.endswith("<turn|>\n<|turn>model\n")
    row = GEMMA4_26B_A4B.render_row(tokenizer, build_rows([item], GEMMA4_26B_A4B)[0])
    assert row[len(prompt) :].startswith("The council adopted the budget [D1.P1].<turn|>")
    generated = "<|channel>thought\nD1.P1.<channel|>It did [D1.P1].<turn|>"
    assert GEMMA4_26B_A4B.split_turn(prompt, generated) == ("", "D1.P1.", "It did [D1.P1].")


@pytest.mark.parametrize(
    "render",
    [
        lambda tokenizer, profile: profile.render_prompt(tokenizer, _item()),
        lambda tokenizer, profile: profile.render_prompt(
            tokenizer, _item(), template_kwargs={"enable_thinking": False}
        ),
        lambda tokenizer, profile: general_check.render_prompt(tokenizer, profile, {"prompt": "What is 2 + 3?"}),
        lambda tokenizer, profile: general_check.render_prompt(
            tokenizer, profile, {"prompt": "What is the area of a square of side 4?", "tools": TOOLS}
        ),
    ],
    ids=["eval", "eval-thinking-off", "general", "general-tools"],
)
def test_gemma4_prompts_render_as_halos_template_renders_them(render):
    # The base's eval and general-check numbers were measured with Halo's template, so no prompt may change.
    assert GEMMA4_26B_A4B.template_text != HALO_GEMMA4.template_text
    assert render(_tokenizer(), GEMMA4_26B_A4B) == render(_tokenizer(), HALO_GEMMA4)


def test_gemma4_closes_a_turns_reasoning_as_the_model_does():
    tokenizer, row = _tokenizer(), build_rows([_item()], GEMMA4_26B_A4B)[0]
    row["messages"][-1]["reasoning_content"] = "D1.P1 says so."
    ours, halos = GEMMA4_26B_A4B.render_row(tokenizer, row), HALO_GEMMA4.render_row(tokenizer, row)
    assert "<|turn>model\n<|channel>thought\nD1.P1 says so.<channel|>The council adopted" in ours
    assert halos.replace("D1.P1 says so.\n<channel|>", "D1.P1 says so.<channel|>") == ours


def test_nemotron_pins_thinking_off_and_reads_the_answer_after_the_closed_block():
    assert NEMOTRON_3_5_LIGHTNING.eval_template_kwargs == {"enable_thinking": False}
    assert "reasoning_effort" not in build_rows([_item()], NEMOTRON_3_5_LIGHTNING)[0]
    prompt = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think></think>"
    assert NEMOTRON_3_5_LIGHTNING.split_turn(prompt, "It did [D1.P1].") == ("<think></think>", "", "It did [D1.P1].")


def test_inkling2_opens_the_model_message_after_the_level_and_the_question():
    tokenizer, item = _tokenizer(), _item()
    prompt = INKLING2_MINI.render_prompt(tokenizer, item)
    level = "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
    assert f"{level}<|message_user|><|content_text|>Document D1: Budget" in prompt
    assert prompt.endswith(f"Question: {item['question']}<|end_message|><|message_model|>")
    row = INKLING2_MINI.render_row(tokenizer, build_rows([item], INKLING2_MINI)[0])
    assert row == f"{prompt}<|content_text|>{item['reference_reply']}<|end_message|><|content_model_end_sampling|>"
    generated = (
        "<|content_thinking|>D1.P1 says so.<|end_message|><|message_model|><|content_text|>It did [D1.P1]."
        "<|end_message|>"
    )
    assert INKLING2_MINI.split_turn(prompt, generated) == ("", "D1.P1 says so.", "It did [D1.P1].")


def test_the_pinned_inkling2_template_renders_as_the_release_and_opens_the_model_message():
    try:
        path = hf_hub_download(
            INKLING2_MINI.hub_id, "chat_template.jinja", revision=INKLING2_MINI.revision, token=False
        )
    except OSError as error:
        pytest.skip(f"Inkling-2-Mini's chat template is neither cached nor downloadable: {error}")
    tokenizer = _tokenizer()
    reply = {"role": "assistant", "content": "It did [D1.P1].", "reasoning_content": "D1.P1 says so."}
    messages = build_rows([_item()], INKLING2_MINI)[0]["messages"][:2]

    def render(template: str, conversation: list[dict], generation: bool) -> str:
        return tokenizer.apply_chat_template(
            conversation,
            chat_template=template,
            add_generation_prompt=generation,
            tokenize=False,
            reasoning_effort="low",
        )

    release = pathlib.Path(path).read_text(encoding="utf-8")
    assert render(INKLING2_MINI.template_text, [*messages, reply], False) == render(release, [*messages, reply], False)
    assert render(INKLING2_MINI.template_text, messages, True) == render(release, messages, True) + "<|message_model|>"


def test_require_profile_names_the_known_models():
    assert require_profile("Qwen/Qwen3.5-9B").revision == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    with pytest.raises(ValueError, match="Qwen/Qwen3.5-0.8B"):
        require_profile("Qwen/Qwen3-4B-Instruct-2507")


class _Tokenizer:
    """Characters as ids; ``adds_bos`` makes the post-processor prepend BOS (id 0, text <s>)."""

    bos_token, bos_token_id = "<s>", 0

    def __init__(self, adds_bos: bool):
        self.adds_bos = adds_bos

    def __call__(self, text: str, add_special_tokens: bool) -> dict:
        ids, rest = [], text
        while rest:
            if rest.startswith(self.bos_token):
                ids.append(self.bos_token_id)
                rest = rest[len(self.bos_token) :]
            else:
                ids.append(ord(rest[0]))
                rest = rest[1:]
        return {"input_ids": [self.bos_token_id] * (add_special_tokens and self.adds_bos) + ids}


def test_prompt_ids_keep_one_bos_where_the_post_processor_owns_it():
    owner, verbatim = _Tokenizer(adds_bos=True), _Tokenizer(adds_bos=False)
    assert prompt_token_ids(owner, "<s>ab") == [0, ord("a"), ord("b")]
    assert prompt_token_ids(owner, "ab") == [0, ord("a"), ord("b")]
    assert prompt_token_ids(verbatim, "ab") == [ord("a"), ord("b")]
    assert prompt_token_ids(verbatim, "<s>ab") == [0, ord("a"), ord("b")]
    with pytest.raises(ValueError, match="BOS past its first token"):
        prompt_token_ids(owner, "<s>a<s>b")


def test_tokenizers_load_on_the_backend_halo_trains_with(monkeypatch):
    # Where mistral_common is installed (the vLLM image), AutoTokenizer would otherwise give Ministral mistral_common's
    # backend, whose rendered prompt re-encodes [SYSTEM_PROMPT], [INST] and [/INST] as plain text.
    calls = []
    monkeypatch.setattr(
        model_profiles.AutoTokenizer, "from_pretrained", lambda model, **kwargs: calls.append((model, kwargs))
    )
    load_tokenizer(MINISTRAL_3_8B.hub_id, MINISTRAL_3_8B.revision)
    assert calls == [(MINISTRAL_3_8B.hub_id, {"revision": MINISTRAL_3_8B.revision, "mistral_format": False})]


def test_every_module_loads_its_tokenizer_through_load_tokenizer():
    modules = [
        path
        for path in (ROOT / "competition/grounded").glob("*.py")
        if not path.name.startswith("test_") and path.name != "model_profiles.py"
    ]
    assert sorted(path.name for path in modules if "AutoTokenizer" in path.read_text(encoding="utf-8")) == []
