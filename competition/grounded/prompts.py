"""The grounded-answering prompt, shared by data generation, SFT and eval: the pinned system prompt with its
reasoning strength, the abstention sentence, the passage ids, and how an item's documents and question render into
chat messages.
"""

ABSTENTION = "The documents do not answer this question."
# Muse Glimmer's pinned level; a model with no reasoning control renders with None (model_profiles.py).
REASONING_STRENGTH = "low"

_RULES = (
    "You answer questions using only the documents in the user's message. Each document is split into passages, "
    "and each passage starts with its id in square brackets, such as [D1.P3].\n\n"
    "Rules:\n"
    "1. Use only what the documents state. Do not add facts from outside knowledge.\n"
    "2. Cite after every claim: end each sentence with the ids of the passages that support it, in square "
    "brackets, such as [D1.P3] or [D1.P3][D2.P1]. Cite only ids that appear in the documents.\n"
    "3. Answer briefly and directly, in one to three sentences.\n"
    f"4. If the documents do not contain the answer, reply exactly: {ABSTENTION} You may add one sentence "
    "saying what the documents do cover, with its citation."
)


def system_prompt(reasoning_strength: str | None = REASONING_STRENGTH) -> str:
    """Return the system prompt. With a reasoning strength it ends by stating it, so the chat template adds no level
    of its own; with None (a model that has no reasoning control) it is the rules alone."""
    if reasoning_strength is None:
        return _RULES
    return f"{_RULES}\n\nReasoning strength: {reasoning_strength}."


def passage_id(doc_index: int, passage_index: int) -> str:
    """Return the id of a bundle's passage, both indexes 1-based: `D{doc}.P{passage}`; items store it as `pid`."""
    return f"D{doc_index}.P{passage_index}"


def render_documents(documents: list[dict]) -> str:
    """Render documents with their passage ids; raises if a stored `pid` is not the id of its position."""
    blocks = []
    for k, doc in enumerate(documents, start=1):
        lines = [f"Document D{k}: {doc['title']}"]
        if doc.get("published"):
            lines[0] += f"\nPublished: {doc['published']}"
        for m, passage in enumerate(doc["passages"], start=1):
            pid = passage_id(k, m)
            if passage["pid"] != pid:
                raise ValueError(f"passage {passage['pid']!r} sits at position {pid}; renumber the bundle")
            lines.append(f"[{pid}] {passage['text']}")
        blocks.append("\n\n".join(lines))
    return "\n\n".join(blocks)


def build_messages(item: dict, reasoning_strength: str | None = REASONING_STRENGTH) -> list[dict]:
    """Return an item's prompt messages: the system prompt (see `system_prompt`), then a user turn holding its
    documents and question."""
    user = f"{render_documents(item['documents'])}\n\nQuestion: {item['question']}"
    return [{"role": "system", "content": system_prompt(reasoning_strength)}, {"role": "user", "content": user}]
