"""Document similarity: word-shingle Jaccard for near-duplicate text, TF-IDF cosine for a shared topic, and the rare
named entities two documents share."""

import re
from collections import defaultdict
from itertools import combinations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_TOKEN = re.compile(r"[a-z0-9]+")
# Runs of capitalized words ("Motorola Solutions", "El Paso ISD"), joined by a few lowercase connectors.
_ENTITY = re.compile(r"\b[A-Z][\w&'-]*(?:(?:\s+(?:of|the|and|de|for))?\s+[A-Z][\w&'-]*)*")
_FUNCTION_WORDS = frozenset(
    "the a an in on at for but and this that these those it he she they we his her their its our as after before "
    "when while if what who how why where which there here then also more most some many new should can could do "
    "does did is are was were will would may might must i you monday tuesday wednesday "
    "thursday friday saturday sunday january february march april may june july august september october november "
    "december".split()
)


def shingles(text: str, n: int = 5) -> set[int]:
    """Return the hashed word n-grams of lowercased alphanumeric tokens."""
    tokens = _TOKEN.findall(text.lower())
    return {hash(" ".join(tokens[i : i + n])) for i in range(max(len(tokens) - n + 1, 1))}


def near_duplicate_pairs(texts: list[str], threshold: float, max_df: float = 0.05) -> list[tuple[int, int, float]]:
    """Return (i, j, jaccard) for every pair of texts whose 5-gram shingle Jaccard is at least `threshold`.

    Shingles held by more than `max_df` of the texts are boilerplate and only skipped when finding candidate pairs;
    each candidate's Jaccard is exact over all its shingles.
    """
    sets = [shingles(t) for t in texts]
    postings: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(sets):
        for h in s:
            postings[h].append(i)
    limit = max(2, int(max_df * len(texts)))
    candidates: set[tuple[int, int]] = set()
    for docs in postings.values():
        if 1 < len(docs) <= limit:
            candidates.update(combinations(docs, 2))
    pairs = []
    for i, j in sorted(candidates):
        jaccard = len(sets[i] & sets[j]) / len(sets[i] | sets[j])
        if jaccard >= threshold:
            pairs.append((i, j, jaccard))
    return pairs


def tfidf_matrix(texts: list[str]):
    """Return L2-normalized TF-IDF rows (sparse) over English words, so a row product is a cosine."""
    vectorizer = TfidfVectorizer(stop_words="english", min_df=1, max_df=0.5, sublinear_tf=True, dtype=np.float32)
    return vectorizer.fit_transform(texts)


def cosine_matrix(rows_a, rows_b) -> np.ndarray:
    """Return the dense cosine matrix between two sets of L2-normalized sparse rows."""
    return (rows_a @ rows_b.T).toarray()


def named_entities(text: str) -> set[str]:
    """Return the lowercased runs of capitalized words a text names, without a leading function word ("The"); a single
    word counts only if the text capitalizes it mid-sentence and never writes it in lowercase."""
    found = set()
    for match in _ENTITY.finditer(text):
        words = match.group(0).split()
        while words and words[0].lower() in _FUNCTION_WORDS:
            words = words[1:]
        if len(words) == 1 and (
            re.search(rf"\b{re.escape(words[0].lower())}\b", text)
            or not re.search(rf"[a-z,;:]\s+{re.escape(words[0])}\b", text)
        ):
            continue  # a common word: written in lowercase too, or capitalized only where a sentence starts
        name = " ".join(words).strip("'-").lower()
        if len(name) >= 4:
            found.add(name)
    return found


def shared_rare_entities(entities: list[set[str]], max_df: float = 0.05) -> list[list[set[str]]]:
    """Return, for each pair of documents, the entities both name among those named by at most `max_df` of all
    documents (and at most 3 when that is larger), so generic names ("Tuesday", "U.S.") do not count."""
    df: dict[str, int] = defaultdict(int)
    for names in entities:
        for name in names:
            df[name] += 1
    limit = max(3, int(max_df * len(entities)))
    rare = [{n for n in names if df[n] <= limit} for names in entities]
    return [[a & b for b in rare] for a in rare]
