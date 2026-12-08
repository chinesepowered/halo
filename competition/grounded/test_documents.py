"""Cleaning, filtering, dating and passage splitting of scraped pages.

Run: python -m pytest competition/grounded/test_documents.py
"""

from datetime import date

from documents import (
    count_words,
    extract_body,
    is_fresh,
    reject_body,
    reject_url,
    resolve_published,
    split_passages,
)


def _paragraph(topic: str, n: int, words: int = 40) -> str:
    """Return about `words` words of English prose in sentences of ten words, tagged `<topic><n>` up front."""
    sentence = "The council said that the plan will start in the spring."
    count = max(1, round((words - 1) / 10))
    return f"{topic}{n}word0 " + " ".join([sentence] * count)


def test_body_is_the_run_after_the_title_heading_not_the_longer_comments():
    article = "\n\n".join(_paragraph("article", n) for n in range(5))
    comments = "\n\n".join(_paragraph("comment", n, words=60) for n in range(8))
    nav = "\n".join(f"- [Section {n}](https://example.com/s{n})" for n in range(10))
    markdown = f"{nav}\n\n# Council adopts the 2027 budget\n\n{article}\n\n## 12 Comments\n\n{comments}"
    body = " ".join(extract_body(markdown, "Council adopts the 2027 budget - Example News"))
    assert "article0word0" in body and "article4word0" in body
    assert "comment" not in body


def test_link_only_list_items_are_dropped_and_plain_bullets_kept():
    article = "\n\n".join(_paragraph("article", n) for n in range(3))
    bullets = "\n".join(f"- Fixed an issue where the sync service {n} stopped after a restart" for n in range(3))
    related = "\n".join(
        f"- [Other headline number {n} about something else entirely](https://x.com/{n})" for n in range(4)
    )
    markdown = f"# Release 4.2\n\n{article}\n\n{bullets}\n\n{_paragraph('tail', 0)}\n\n{related}"
    body = "\n".join(extract_body(markdown, "Release 4.2"))
    assert "sync service 2 stopped" in body
    assert "Other headline" not in body


def test_body_ends_at_the_author_bio_before_a_second_article():
    first = "\n\n".join(_paragraph("first", n) for n in range(5))
    second = "\n\n".join(_paragraph("second", n) for n in range(5))
    bio = "Jane Roe is a senior reporter with Example News. Reach her at jane@example.com ."
    body = " ".join(extract_body(f"{first}\n\n{bio}\n\n{second}", "Unrelated title"))
    assert "first4word0" in body
    assert "second" not in body and "Reach her" not in body


def test_reject_body_names_paywalls_and_injected_instructions():
    filler = [_paragraph("x", n, words=90) for n in range(6)]
    assert reject_body("t", filler, "en") is None
    assert reject_body("t", [*filler, "Subscribe to continue reading this story."], "en") == "paywall"
    for injected in (
        "The forum post asked readers to forget the earlier rules of the game.",
        "The archived page still showed a heading that read system prompt: none.",
    ):
        assert reject_body("t", [*filler, injected], "en") == "injection_text"
    assert reject_body("t", filler[:2], "en") == "too_short"
    assert reject_body("t", filler, "de") == "not_english"


def test_consent_text_banners_calendars_and_captions_leave_the_body():
    article = "\n\n".join(_paragraph("article", n) for n in range(4))
    consent = "We and our vendors store and/or access information on a device to show personalised ads to you."
    banner = "A .gov website belongs to an official government organization in the United States."
    calendar = (
        "| M | T | W | T | F |\n| --- | --- | --- | --- | --- |\n| 1 | 2 | 3 | 4 | 5 |\n| 8 | 9 | 10 | 11 | 12 |"
    )
    caption = "A camera sits outside a store in Ohio, July 27, 2026. REUTERS/Jim Doe Purchase Licensing Rights"
    markdown = f"{banner}\n\n{calendar}\n\n{caption}\n\n{article}\n\n{consent}"
    body = "\n".join(extract_body(markdown, "Unrelated title"))
    assert "article3word0" in body
    for noise in ("personalised ads", ".gov website", "| T |", "REUTERS"):
        assert noise not in body


def test_published_date_prefers_metadata_then_search_date_then_body_text():
    today = date(2026, 12, 3)
    meta = {"publishedTime": "2026-11-27T09:30:00+00:00", "title": "t"}
    assert resolve_published(meta, [], None, today) == (date(2026, 11, 27), "metadata:publishedtime")
    assert resolve_published({}, [], "2 weeks ago", today) == (date(2026, 11, 19), "search:relative")
    body = ["Published 1:30 am Friday, November 20, 2026", "Text."]
    assert resolve_published({}, body, None, today) == (date(2026, 11, 20), "body_text")
    assert resolve_published({}, ["No date here."], None, today) == (None, "none")


def test_passages_keep_paragraph_boundaries_and_stay_near_60_to_150_words():
    paragraphs = [_paragraph("p", n, words=w) for n, w in enumerate((30, 45, 120, 70, 20, 260, 15))]
    passages = split_passages(paragraphs)
    sizes = [count_words(p) for p in passages]
    assert all(30 <= s <= 190 for s in sizes), sizes
    assert " ".join(passages).split() == " ".join(paragraphs).split()
    for paragraph in paragraphs[:5]:
        assert any(paragraph in passage for passage in passages)


def test_reject_url_skips_blocked_index_evergreen_and_file_urls():
    assert reject_url("https://www.youtube.com/watch?v=1") == "blocked_domain"
    assert reject_url("https://news.example.com/") == "index_url"
    assert reject_url("https://news.example.com/tag/budget/") == "index_url"
    assert reject_url("https://example.ai/academy/zero-trust/") == "index_url"
    assert reject_url("https://example.gov/report.pdf") == "file_url"
    assert reject_url("https://news.example.com/2026/11/27/council-adopts-budget/") is None


def test_fresh_unless_every_year_the_page_names_is_before_2026():
    url = "https://news.example.com/story"
    assert is_fresh("Council adopts budget", ["The council voted on Tuesday.", "It passed 7-2."], url)
    assert is_fresh("Recall expands", ["Model years 2014 to 2019 are affected.", "Owners get letters in 2027."], url)
    assert is_fresh("Toledo 34-31 Ohio (Nov 27, 2026)", ["Toledo won on a late field goal."], url)
    assert not is_fresh(
        "Design validation", ["A 2024 survey found that firms build faster.", "Since 2016, teams test."], url
    )
    assert not is_fresh("Gift announced", ["The university received the gift in December 2020."], url)
    assert is_fresh("Measles cases confirmed", ["Adults born before 1957 are considered immune."], url)
    assert is_fresh("Match report", ["Their last win here came in 2019."], "https://e.com/2026/11/21/match-report")
    assert not is_fresh("Burial ground", ["Digging began in 2023."], "https://e.com/2000-year-old-burial-ground")
