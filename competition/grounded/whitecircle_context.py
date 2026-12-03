"""What White Circle reads of a grounded reply in compact mode: the question and the passages the reply cites, plus,
for a reply that abstains or cites no passage of the documents, the passages most related to the question; parsed
back from the rendered prompt, which must render back exactly. The probe found the judge missing passages deep in a
long prompt, so it gets these few thousand characters in place of the whole bundle."""

import math
import re
from collections import Counter

from prompts import ABSTENTION, render_documents
from scoring import cited_ids

QUESTION_MARK = "\n\nQuestion: "
# Passages added for a reply that abstains or cites nothing: at most this many, the first always, the rest while the
# shown passages' characters, the cited ones included, stay within the budget.
RELATED_PASSAGES = 4
RELATED_CHARS = 3000
COMPACT_SYSTEM = (
    "The assistant answers the question in the user's message using only the passages there, each starting with its "
    "id in square brackets, such as [D1.P3], and cites the supporting passage ids after every claim. If the passages "
    f"do not contain the answer, it replies exactly: {ABSTENTION} It may add one sentence saying what the passages do "
    "cover, with its citation."
)
_WORD_RE = re.compile(r"[a-z0-9]+")


def split_prompt(content: str) -> tuple[list[dict], str] | None:
    """The documents (title, published, passages) and question a user message renders, or None when the message
    does not render back from them exactly."""
    head, mark, question = content.rpartition(QUESTION_MARK)
    if not mark:
        return None
    documents, cursor = [], 0
    while head.startswith(f"Document D{len(documents) + 1}: ", cursor):
        k = len(documents) + 1
        first = head.find(f"\n\n[D{k}.P1] ", cursor)
        if first < 0:
            return None
        title, _, published = head[cursor + len(f"Document D{k}: ") : first].partition("\nPublished: ")
        passages, start = [], first + 2
        while True:
            marker = f"[D{k}.P{len(passages) + 1}] "
            next_passage = head.find(f"\n\n[D{k}.P{len(passages) + 2}] ", start)
            next_document = head.find(f"\n\nDocument D{k + 1}: ", start)
            ends = [end for end in (next_passage, next_document) if end >= 0]
            end = min(ends) if ends else len(head)
            passages.append({"pid": marker[1:-2], "text": head[start + len(marker) : end]})
            if end != next_passage:
                break
            start = end + 2
        documents.append({"title": title, "published": published, "passages": passages})
        cursor = end + 2
    if not documents or render_documents(documents) != head:
        return None
    return documents, question


def related_order(question: str, texts: list[str], k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Indices of ``texts`` by BM25 relevance to ``question``, most related first, ties in text order."""
    if not texts:
        return []
    bags = [Counter(_WORD_RE.findall(text.lower())) for text in texts]
    average = sum(sum(bag.values()) for bag in bags) / len(bags) or 1.0
    frequency = Counter(word for bag in bags for word in bag)
    query = set(_WORD_RE.findall(question.lower()))

    def score(bag: Counter) -> float:
        length = sum(bag.values())
        return sum(
            math.log(1 + (len(bags) - frequency[word] + 0.5) / (frequency[word] + 0.5))
            * bag[word]
            * (k1 + 1)
            / (bag[word] + k1 * (1 - b + b * length / average))
            for word in query
            if bag[word]
        )

    return sorted(range(len(texts)), key=lambda index: (-score(bags[index]), index))


def context_passage_ids(documents: list[dict], question: str, answer: str | None) -> list[str]:
    """The passage ids compact mode shows, in document order: those the answer cites that exist, and when it abstains
    or cites none of them, up to RELATED_PASSAGES more, the most related to the question first, while every shown
    passage together stays within RELATED_CHARS (the first related one always)."""
    texts = {passage["pid"]: passage["text"] for document in documents for passage in document["passages"]}
    cited = [pid for pid in cited_ids(answer or "") if pid in texts]
    related: list[str] = []
    if not cited or (answer or "").startswith(ABSTENTION):
        candidates = [pid for pid in texts if pid not in cited]
        spent = sum(len(texts[pid]) for pid in cited)
        for index in related_order(question, [texts[pid] for pid in candidates]):
            pid = candidates[index]
            if related and (len(related) == RELATED_PASSAGES or spent + len(texts[pid]) > RELATED_CHARS):
                break
            related.append(pid)
            spent += len(texts[pid])
    shown = {*cited, *related}
    return [pid for pid in texts if pid in shown]


def compact_prompt(prompt: list[dict], answer: str | None) -> list[dict] | None:
    """The short system message and a user message of the question and the context passages, under their documents'
    titles; None when the prompt's user message does not parse back into documents and a question."""
    user = next((message for message in prompt if message.get("role") == "user"), None)
    parsed = split_prompt(user.get("content") or "") if user else None
    if parsed is None:
        return None
    documents, question = parsed
    shown = set(context_passage_ids(documents, question, answer))
    blocks = []
    for k, document in enumerate(documents, start=1):
        passages = [f"[{p['pid']}] {p['text']}" for p in document["passages"] if p["pid"] in shown]
        if passages:
            blocks.append("\n\n".join([f"Document D{k}: {document['title']}", *passages]))
    return [
        {"role": "system", "content": COMPACT_SYSTEM},
        {"role": "user", "content": "\n\n".join(blocks) + QUESTION_MARK + question},
    ]
