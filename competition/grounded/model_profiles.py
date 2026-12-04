"""The base models the grounded task evaluates and trains, one profile each: the hub revision, the chat template and
assistant marker both renders use, how the system prompt and the template state its reasoning, how an assistant turn
splits into reasoning and answer, the eval's sampling and vLLM settings, and the tokenizer and token ids Halo trains on
for a rendered prompt. A profile with an SFT recipe agrees with it (test_model_profiles.py)."""

import dataclasses
import pathlib
from dataclasses import dataclass

from prompts import REASONING_STRENGTH, build_messages
from scoring import ReplyFormat, split_reply
from transformers import AutoTokenizer

# The checkout root, which recipe and chat-template paths are relative to.
ROOT = pathlib.Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ModelProfile:
    """One base model.

    ``chat_template`` is a checkout path (None: the model's own template at ``revision``). ``reasoning_strength`` is
    the level the system prompt states (None: no line). ``reasoning_effort`` is the level each SFT row carries in its
    ``reasoning_effort`` column, which the recipe's ``reasoning_effort_field`` hands to the template, and which the
    eval passes too. ``template_kwargs`` are template variables only the eval passes (Halo's SFT render has no other
    channel), so they must leave the prompt a prefix of the training render; build_sft.py checks every row. The
    sampling fields are the eval's defaults; ``multimodal`` makes vLLM run the model text-only;
    ``engine_lora_modules`` restricts vLLM's LoRA wrapping to these module suffixes (None: vLLM's default);
    ``engine_kwargs`` are further vLLM engine arguments the model is served with."""

    hub_id: str
    revision: str
    chat_template: str | None
    assistant_marker: str
    reasoning_strength: str | None
    reasoning_effort: str | None
    template_kwargs: dict[str, object]
    reply_format: ReplyFormat
    temperature: float
    top_p: float
    top_k: int
    multimodal: bool
    engine_lora_modules: tuple[str, ...] | None
    recipe: str | None = None
    engine_kwargs: dict[str, object] = dataclasses.field(default_factory=dict)

    @property
    def template_text(self) -> str | None:
        """The pinned template's text, or None for the model's own; raises when the checkout lacks the file."""
        if self.chat_template is None:
            return None
        path = ROOT / self.chat_template
        if not path.is_file():
            raise FileNotFoundError(
                f"the profile of {self.hub_id} names {self.chat_template}, which the checkout lacks"
            )
        return path.read_text(encoding="utf-8")

    @property
    def eval_template_kwargs(self) -> dict[str, object]:
        """The template variables of the eval's pinned render: the rows' level, then the eval-only variables."""
        level = {} if self.reasoning_effort is None else {"reasoning_effort": self.reasoning_effort}
        return level | self.template_kwargs

    def render_prompt(
        self,
        tokenizer,
        item: dict,
        reasoning_strength: str | None = None,
        template_kwargs: dict[str, object] | None = None,
    ) -> str:
        """The item's prompt text, ending on the generation prompt: the pinned render, or for analysis the system
        prompt at ``reasoning_strength`` and the template under ``template_kwargs`` in place of the pinned ones."""
        messages = build_messages(item, reasoning_strength or self.reasoning_strength)
        variables = self.eval_template_kwargs if template_kwargs is None else template_kwargs
        return tokenizer.apply_chat_template(
            messages, chat_template=self.template_text, add_generation_prompt=True, tokenize=False, **variables
        )

    def render_row(self, tokenizer, row: dict) -> str:
        """An SFT row's text as Halo renders it: its messages, at the level its ``reasoning_effort`` cell holds."""
        level = {} if row.get("reasoning_effort") is None else {"reasoning_effort": row["reasoning_effort"]}
        return tokenizer.apply_chat_template(
            row["messages"], chat_template=self.template_text, tokenize=False, **level
        )

    def split_turn(self, prompt: str, generated: str) -> tuple[str, str, str | None]:
        """The text ``prompt`` already wrote into the assistant turn, then the reasoning and the answer (None when
        the model wrote none) of that turn completed by ``generated``; raises when the prompt opens no turn."""
        if self.assistant_marker not in prompt:
            raise ValueError(f"the prompt holds no assistant marker {self.assistant_marker!r}")
        prefix = prompt.rpartition(self.assistant_marker)[2]
        return (prefix, *split_reply(prefix + generated, self.reply_format))


GLIMMER = ModelProfile(
    hub_id="meta-models/Muse-Glimmer-30B",
    revision="1297fd7dfeac4598948a5d15886968435c81c2b7",
    chat_template="jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
    assistant_marker="<|start|>assistant",
    reasoning_strength=REASONING_STRENGTH,
    reasoning_effort=None,
    template_kwargs={},
    reply_format="channels",
    temperature=0.6,
    top_p=0.95,
    top_k=64,
    multimodal=True,
    engine_lora_modules=None,
    recipe="competition/grounded/sft-glimmer-grounded-lora.yaml",
)
# Qwen3.5 sizes, pinned to thinking off: no level line, and the thinking-off generation prompt ends in the empty think
# block a reasoning-free row opens with. Thinking on at a level is an analysis render (eval.py --template-kwargs).
# The sampling is the model cards' non-thinking set without its presence penalty, which would penalize the repeated
# citation tokens. vLLM wraps only attention and MLP projections, so the GatedDeltaNet layers keep their fused path.
QWEN3_5_0_8B = ModelProfile(
    hub_id="Qwen/Qwen3.5-0.8B",
    revision="2fc06364715b967f1860aea9cf38778875588b17",
    chat_template="jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja",
    assistant_marker="<|im_start|>assistant\n",
    reasoning_strength=None,
    reasoning_effort=None,
    template_kwargs={"enable_thinking": False},
    reply_format="think",
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    multimodal=True,
    engine_lora_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
)
QWEN3_5_4B = dataclasses.replace(
    QWEN3_5_0_8B,
    hub_id="Qwen/Qwen3.5-4B",
    revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    recipe="competition/grounded/sft-qwen3.5-4b-grounded-lora.yaml",
)
QWEN3_5_9B = dataclasses.replace(
    QWEN3_5_0_8B, hub_id="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a"
)
# Qwen3.8's template states a level line unless the level is "medium" or thinking is off, so its rows carry "medium".
QWEN3_8_27B = dataclasses.replace(
    QWEN3_5_0_8B,
    hub_id="Qwen/Qwen3.8-27B",
    revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    chat_template="jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja",
    reasoning_effort="medium",
)
# Harmony with "Reasoning: low" in the system message (the rows' level) and the rules as the developer message, the
# date pinned by the template. vLLM serves the MXFP4 release and wraps only the attention projections, so the MXFP4
# experts keep their own kernel. OpenAI's recommended sampling: temperature 1.0, top_p 1.0.
GPT_OSS_20B = ModelProfile(
    hub_id="openai/gpt-oss-20b",
    revision="6cee5e81ee83917806bbde320786a8fb61efebee",
    chat_template="competition/grounded/templates/gpt-oss-grounded.jinja",
    assistant_marker="<|start|>assistant",
    reasoning_strength=None,
    reasoning_effort="low",
    template_kwargs={},
    reply_format="harmony",
    temperature=1.0,
    top_p=1.0,
    top_k=0,
    multimodal=False,
    engine_lora_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    recipe="competition/grounded/sft-gpt-oss-20b-grounded-lora.yaml",
)
# Thinking off: the template has no levels, and its thinking-off generation prompt ends in the empty think block a
# reasoning-free row opens with. vLLM wraps attention and the Mamba projections and keeps the SSM state in fp32, as
# Halo serves the family. Sampling: the release's generation_config.json.
NEMOTRON_3_5_LIGHTNING = ModelProfile(
    hub_id="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    revision="a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
    chat_template=None,
    assistant_marker="<|im_start|>assistant\n",
    reasoning_strength=None,
    reasoning_effort=None,
    template_kwargs={"enable_thinking": False},
    reply_format="think",
    temperature=1.0,
    top_p=0.95,
    top_k=0,
    multimodal=False,
    engine_lora_modules=("q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"),
    recipe="competition/grounded/sft-nemotron-3.5-lightning-grounded-lora.yaml",
    engine_kwargs={"mamba_ssm_cache_dtype": "float32"},
)
# Thinking on at effort low (the rows' level, stated in the system turn): a reasoning-free row renders no thought
# channel, so the prompt ends on the model turn's opening. The thinking-off prompt adds an empty thought channel no row
# holds. The template is Halo's with the thought channel closed as the model closes it, so a turn renders back with its
# reasoning; every prompt renders as Halo's does. Sampling: the release's generation_config.json.
GEMMA4_26B_A4B = ModelProfile(
    hub_id="google/gemma-4-26B-A4B-it",
    revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    chat_template="competition/grounded/templates/gemma4-grounded.jinja",
    assistant_marker="<|turn>model\n",
    reasoning_strength=None,
    reasoning_effort="low",
    template_kwargs={},
    reply_format="gemma4",
    temperature=1.0,
    top_p=0.95,
    top_k=64,
    multimodal=True,
    engine_lora_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    recipe="competition/grounded/sft-gemma4-26b-a4b-grounded-lora.yaml",
)
# The template states the level as a system message ("Thinking effort level: 0.2"; 0.9 unset). The release's writes
# no generation prompt; the pinned copy opens the model's message, so a reply starts on its first content type. vLLM's
# nightly serves the looped model (images.py) on the release's NVFP4/MXFP8 experts, which take no LoRA, and adds an
# adapter to the packed attention projections (engine_adapter.py names them). Sampling: the release's
# generation_config.json.
INKLING2_MINI = ModelProfile(
    hub_id="thinkingmachines/Inkling-2-Mini",
    revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    chat_template="competition/grounded/templates/inkling2-mini-grounded.jinja",
    assistant_marker="<|message_model|>",
    reasoning_strength=None,
    reasoning_effort="low",
    template_kwargs={},
    reply_format="inkling2",
    temperature=1.0,
    top_p=1.0,
    top_k=0,
    multimodal=True,
    engine_lora_modules=("qkvr", "wo_ud"),
    recipe="competition/grounded/sft-inkling2-mini-grounded-lora.yaml",
)
# Instruct-2512 has no reasoning mode: the reply is all answer. The release ships params.json and
# consolidated.safetensors beside the HF files, which vLLM's auto config format routes to Pixtral under Mistral-native
# names, so the eval forces the HF route, whose module names the adapter keeps. That route applies no llama-4 query
# scale, which is 1.0 below position 16,384, past every prompt and reply here. Neither the card nor
# generation_config.json states a sampling; 0.15 is the temperature Mistral recommends on its Small 3.x instruct cards.
MINISTRAL_3_8B = ModelProfile(
    hub_id="mistralai/Ministral-3-8B-Instruct-2512-BF16",
    revision="fb3313d27dd71163eb24636a1845883489b542f2",
    chat_template=None,
    assistant_marker="[/INST]",
    reasoning_strength=None,
    reasoning_effort=None,
    template_kwargs={},
    reply_format="think",
    temperature=0.15,
    top_p=1.0,
    top_k=0,
    multimodal=True,
    engine_lora_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    recipe="competition/grounded/sft-ministral3-8b-grounded-lora.yaml",
    engine_kwargs={"config_format": "hf", "load_format": "hf", "tokenizer_mode": "hf"},
)
PROFILES = {
    profile.hub_id: profile
    for profile in (
        GLIMMER,
        QWEN3_5_0_8B,
        QWEN3_5_4B,
        QWEN3_5_9B,
        QWEN3_8_27B,
        GPT_OSS_20B,
        NEMOTRON_3_5_LIGHTNING,
        GEMMA4_26B_A4B,
        INKLING2_MINI,
        MINISTRAL_3_8B,
    )
}


def require_profile(model: str) -> ModelProfile:
    """The profile of a hub id; raises naming the known ones when there is none."""
    if model not in PROFILES:
        raise ValueError(f"no profile for {model!r}: add one to model_profiles.PROFILES (known: {sorted(PROFILES)})")
    return PROFILES[model]


def load_tokenizer(model: str, revision: str | None = None):
    """The tokenizer of ``model`` (a hub id or a directory) on the tokenizers backend Halo trains with. Where
    mistral_common is installed, as in the vLLM image, AutoTokenizer would give a release with tekken.json
    mistral_common's backend, whose rendered text re-encodes control tokens such as [INST] as plain text."""
    return AutoTokenizer.from_pretrained(model, revision=revision, mistral_format=False)


def prompt_token_ids(tokenizer, text: str) -> list[int]:
    """A rendered generation prompt's ids as Halo tokenizes one (halo.data.chat_render.tokenize_rendered with
    for_generation): where the tokenizer's post-processor prepends BOS, the rendered BOS gives way to it; any other
    tokenizer reads the text verbatim. Raises when a BOS sits anywhere but first."""
    bos = tokenizer.bos_token_id
    adds_bos = bos is not None and tokenizer("", add_special_tokens=True)["input_ids"][:1] == [bos]
    if adds_bos and text.startswith(tokenizer.bos_token):
        text = text[len(tokenizer.bos_token) :]
    ids = [bos] * adds_bos + tokenizer(text, add_special_tokens=False)["input_ids"]
    if bos is not None and bos in ids[1:]:
        raise ValueError("the rendered prompt holds a BOS past its first token")
    return ids
