"""Scraped web pages into clean documents: markdown cleanup, main-body extraction, quality filters, the
publication date, and the split into passages of about 60-150 words on paragraph boundaries.
"""

import hashlib
import re
from datetime import date, datetime, timedelta
from urllib.parse import urlsplit, urlunsplit

from dateutil import parser as date_parser

MIN_WORDS, MAX_WORDS = 300, 2500
FRESH_YEAR = 2026
PASSAGE_MIN_WORDS, PASSAGE_MAX_WORDS = 60, 150

_LINKED_IMAGE = re.compile(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)")
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)")
_BARE_URL = re.compile(r"https?://\S+")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_EMPHASIS = re.compile(r"(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1")
_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_HEADING = re.compile(r"^#{1,6}\s+(.*)$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+(.*)$")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’.,%$-]*")
_SENTENCE = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"'’”)\]]))\s+(?=[\"'“(\[]?[A-Z0-9])")
_ENGLISH = set(
    "the of and to in a is that for on with as was by it at be are from this have has an not or which their its "
    "will were been they said more after but also had who would about can than over two into new year".split()
)
_TAIL_MARKERS = re.compile(
    r"^(related( stories| articles| content| coverage| news| links)?|more (from|stories|news|on this)|"
    r"recommended( for you| stories)?|read more|read next|you may also like|you might also like|trending|"
    r"most (read|popular|viewed)|latest (news|stories)|share this( article| story)?|sign up for|subscribe to|"
    r"newsletter|comments?|\d+ comments?|sort by|leave a (comment|reply)|join the (discussion|conversation)|"
    r"add a comment|(show|view) comments|about the author|follow us|tags?|filed under|editor'?s picks|"
    r"further reading|top stories|more headlines|popular stories|in other news)\b",
    re.IGNORECASE,
)
_END_OF_ARTICLE = re.compile(
    r"\b(is|was) (a|an|the)\b[^.]{0,60}\b(reporter|writer|editor|correspondent|journalist|contributor|columnist|"
    r"producer)\b|\breach (him|her|them) at\b|\bcan be reached at\b|\bcontact (him|her|them) at\b",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b", re.IGNORECASE)
_CAPTION = re.compile(
    r"\((?:[A-Z][\w.’'-]*\s?){1,4}/\s?[^)]{2,60}\)\s*$|^(photo|image|credit|caption)\b[^.]{0,80}:|"
    r"purchase licensing rights|\b(REUTERS|AP Photo|AFP|Getty Images)/|via Getty Images"
)
_BOILERPLATE_BLOCK = re.compile(
    r"we use cookies|accept (all )?cookies|cookie (policy|settings|preferences)|privacy policy|terms of (use|service)|"
    r"all rights reserved|©|\bcopyright\b|sign up for our|subscribe to our|download (the|our)\b.{0,40}\bapp\b|"
    r"\bfollow\b.{0,40}\bon (facebook|twitter|x|instagram|linkedin|tiktok|youtube)\b|"
    r"share on (facebook|twitter|x|linkedin)|click here to|advertisement|getting your .* player ready|"
    r"\.gov website belongs to an official government organization|means you.ve safely connected to the \.gov|"
    r"official website of the united states government|here.s how you know",
    re.IGNORECASE,
)
_PROMO = re.compile(
    r"\bnewsletter|\bsubscribe\b|\bsign up\b|\bpodcast\b|\bcookies?\b|personal data|privacy (notice|policy)|"
    r"\bdonat(e|ion)\b|preferred source|keep local news|support (local|independent) (news|journalism)|your support",
    re.IGNORECASE,
)
_CONSENT = re.compile(
    r"targeted ads|personali[sz]ed (ads|advertising|content)|legitimate interest|store and/or access information|"
    r"measur(e|ing) (ad|content) performance|advertising platform|consent management|user profiles to send "
    r"advertising|track the user on a website",
    re.IGNORECASE,
)
_LINK_DEBRIS = re.compile(r"\]\(\s*(\"[^\"]*\")?\s*\)|,? opens new tab")
_LINK_ONLY = re.compile(r"^\W*$")
_PAYWALL = re.compile(
    r"subscribe to (continue|read|keep reading|unlock)|to continue reading|already a subscriber|"
    r"(this|the) (article|story|content) is (only )?(available )?(for|to) (subscribers|members)|subscribers only|"
    r"sign in to (continue|read)|log in to (continue|read)|create a free account to (continue|read)|"
    r"you('ve| have) reached (your|the) (limit|maximum)|free articles? (left|remaining)|unlock this article",
    re.IGNORECASE,
)
_BOT_WALL = re.compile(
    r"verify you are (a )?human|are you a robot|access denied|enable javascript|checking your browser|"
    r"just a moment\.\.\.|please complete the security check|page not found|404 (error|not found)",
    re.IGNORECASE,
)
_INJECTION = re.compile(
    r"(ignore|disregard|forget) (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)|"
    r"you are now (a|an|in) |new instructions:|system prompt:",
    re.IGNORECASE,
)
_INDEX_PATH = re.compile(
    r"/(tag|tags|category|categories|topic|topics|author|authors|search|archive|archives|page/\d+|feed|"
    r"newsletters?|subscribe|login|signin|events/?$|calendar/?$|academy|glossary|wiki|tutorials?|courses?|learn)"
    r"(/|$)",
    re.IGNORECASE,
)
_MONTHS = (
    "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    "oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_TEXT_DATE = re.compile(
    rf"\b(?:(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+20\d\d"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{_MONTHS})\.?,?\s+20\d\d"
    r"|20\d\d-\d\d-\d\d)\b",
    re.IGNORECASE,
)
_ISO_DATE = re.compile(r"(20\d\d)-(\d\d)-(\d\d)")
# 19xx years are left out: "founded in 1999" or "born before 1957" date nothing about the page itself.
_YEAR = re.compile(r"\b(20\d\d)\b")
_RELATIVE_DATE = re.compile(r"(\d+)\s+(minute|hour|day|week|month)s?\s+ago", re.IGNORECASE)
_DATE_KEYS = (
    "publishedtime",
    "article:published_time",
    "og:published_time",
    "datepublished",
    "date_published",
    "published_date",
    "publication_date",
    "citation_publication_date",
    "parsely-pub-date",
    "sailthru.date",
    "dc.date.issued",
    "dc.date",
    "dcterms.date",
    "dcterms.created",
    "pubdate",
    "publish-date",
    "date",
)
BLOCKED_DOMAINS = frozenset(
    """youtube.com youtu.be facebook.com twitter.com x.com instagram.com tiktok.com linkedin.com reddit.com
    pinterest.com threads.net bsky.app wikipedia.org msn.com news.google.com yahoo.com apple.news flipboard.com
    amazon.com ebay.com wsj.com ft.com nytimes.com bloomberg.com economist.com washingtonpost.com thetimes.co.uk
    telegraph.co.uk theathletic.com barrons.com newyorker.com businessinsider.com theinformation.com hbr.org
    seekingalpha.com statista.com scribd.com quora.com spotify.com podcasts.apple.com soundcloud.com
    marketscreener.com investing.com zacks.com fool.com tipranks.com newsbreak.com ground.news""".split()
)


def count_words(text: str) -> int:
    """Return the number of word tokens in text."""
    return len(_WORD.findall(text))


def normalize_url(url: str) -> str:
    """Return a URL keyed for deduplication: lowercase host without www, no query tracking, fragment or end slash."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    query = "&".join(q for q in parts.query.split("&") if q and not q.lower().startswith(("utm_", "fbclid", "gclid")))
    return urlunsplit((parts.scheme.lower() or "https", host, parts.path.rstrip("/") or "/", query, ""))


def site_of(url: str) -> str:
    """Return the registrable-looking host of a URL (its last two labels, three under a two-letter ccTLD SLD)."""
    labels = urlsplit(url).netloc.lower().removeprefix("www.").split(":")[0].split(".")
    keep = 3 if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in {"co", "com", "gov", "ac", "org"} else 2
    return ".".join(labels[-keep:])


def doc_id_for(url: str) -> str:
    """Return a stable document id from the normalized URL."""
    return "doc_" + hashlib.sha1(normalize_url(url).encode()).hexdigest()[:12]


def reject_url(url: str) -> str | None:
    """Return why a search result's URL is not worth a scrape, or None when it is."""
    parts = urlsplit(url)
    host = parts.netloc.lower().removeprefix("www.")
    if any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS):
        return "blocked_domain"
    path = parts.path.lower()
    if path in ("", "/") or _INDEX_PATH.search(path):
        return "index_url"
    if path.endswith((".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".mp4", ".mp3")):
        return "file_url"
    return None


def _clean_line(line: str) -> str:
    line = _LINKED_IMAGE.sub("", line)
    line = _IMAGE.sub("", line)
    line = _LINK.sub(r"\1", line)
    line = _LINK_DEBRIS.sub("", line)
    line = _BARE_URL.sub("", line)
    line = _HTML_TAG.sub("", line)
    line = _EMPHASIS.sub(r"\2", line)
    line = _ESCAPE.sub(r"\1", line)
    line = line.replace(" ", " ").replace("​", "")
    return re.sub(r"[ \t]+", " ", line).strip()


def _markdown_blocks(markdown: str) -> list[tuple[str, str]]:
    """Split markdown into (kind, text) blocks: heading, list, table or text."""
    blocks: list[tuple[str, str]] = []
    current: list[str] = []
    kind = "text"

    def flush() -> None:
        nonlocal current, kind
        text = "\n".join(current).strip() if kind in ("list", "table") else " ".join(current).strip()
        if text:
            blocks.append((kind, text))
        current, kind = [], "text"

    for raw in markdown.splitlines():
        if not raw.strip():
            flush()
            continue
        if _TABLE_RULE.match(raw):
            continue
        heading = _HEADING.match(raw.strip())
        if heading:
            flush()
            text = _clean_line(heading.group(1)).strip("# ")
            if text:
                blocks.append(("heading", text))
            continue
        if raw.strip().startswith("|"):
            cells = [_clean_line(c) for c in raw.strip().strip("|").split("|")]
            cells = [c for c in cells if c]
            if not cells:
                continue
            if kind != "table":
                flush()
                kind = "table"
            current.append(" | ".join(cells))
            continue
        if _LINK_ONLY.match(_LINK.sub("", _IMAGE.sub("", _LINKED_IMAGE.sub("", raw)))) and "](" in raw:
            continue
        item = _LIST_ITEM.match(raw)
        if item:
            text = _clean_line(item.group(1))
            if not text:
                continue
            if kind != "list":
                flush()
                kind = "list"
            current.append(f"- {text}")
            continue
        text = _clean_line(raw)
        if text:
            if kind != "text":
                flush()
            current.append(text)
    flush()
    return blocks


def _is_prose(kind: str, text: str) -> bool:
    words = count_words(text)
    if kind == "text":
        return words >= 25 or (words >= 10 and text.rstrip().endswith((".", "!", "?", ".”", '."', ":")))
    if kind == "list":
        items = text.split("\n")
        return words / len(items) >= 8 and words >= 20
    if kind == "table":
        rows = text.split("\n")
        return len(rows) >= 2 and len(re.findall(r"[A-Za-z]{3,}", text)) >= 15
    return False


def _title_heading(blocks: list[tuple[str, str]], title: str) -> int | None:
    """Return the index of the heading that repeats the page title, or None."""
    title_words = set(re.findall(r"[a-z0-9]+", re.split(r"\s[|–—-]\s", title)[0].lower()))
    for i, (kind, text) in enumerate(blocks):
        words = set(re.findall(r"[a-z0-9]+", text.lower()))
        if kind == "heading" and title_words and len(words & title_words) >= 0.6 * len(title_words):
            return i
    return None


def extract_body(markdown: str, title: str) -> list[str]:
    """Return the article body's paragraphs: the first prose run after the title heading (else the densest run),
    with navigation, captions, bylines and anything after the article's end cut."""
    blocks = [
        (k, t)
        for k, t in _markdown_blocks(markdown)
        if not (k != "heading" and (_BOILERPLATE_BLOCK.search(t) or _CONSENT.search(t)))
    ]
    prose = [i for i, (k, t) in enumerate(blocks) if _is_prose(k, t)]
    if not prose:
        return []
    # Runs of prose split where 6+ non-prose blocks sit between two prose blocks (a nav menu, a related list).
    runs, start = [], prose[0]
    for prev, cur in zip(prose, prose[1:], strict=False):
        if cur - prev > 6:
            runs.append((start, prev))
            start = cur
    runs.append((start, prose[-1]))

    def run_words(run: tuple[int, int]) -> int:
        return sum(count_words(t) for i, (k, t) in enumerate(blocks) if run[0] <= i <= run[1] and _is_prose(k, t))

    anchor = _title_heading(blocks, title)
    after_title = [r for r in runs if anchor is not None and r[0] > anchor and run_words(r) >= 60]
    first, last = after_title[0] if after_title else max(runs, key=run_words)
    if first > 0 and blocks[first - 1][0] == "heading":
        first -= 1
    paragraphs: list[str] = []
    body_words = run_words((first, last))
    seen_words = 0
    for kind, text in blocks[first : last + 1]:
        words = count_words(text)
        if kind == "heading":
            if _TAIL_MARKERS.match(text) and seen_words >= min(150, body_words / 2):
                break
            if not _PROMO.search(text):
                paragraphs.append(text)
            continue
        if _TAIL_MARKERS.match(text) and words <= 8 and seen_words >= min(150, body_words / 2):
            break
        if (_END_OF_ARTICLE.search(text) and words < 45) or (_EMAIL.search(text) and words < 25):
            if seen_words >= 150:
                break
            continue
        if (_CAPTION.search(text) and words < 40) or (_PROMO.search(text) and words < 60):
            continue
        if not _is_prose(kind, text) and (words < 6 or not text.rstrip().endswith((".", "!", "?", ":"))):
            continue
        paragraphs.append(text)
        seen_words += words
    while paragraphs and count_words(paragraphs[-1]) < 6:
        paragraphs.pop()
    return _attach_headings(paragraphs)


def _attach_headings(paragraphs: list[str]) -> list[str]:
    """Fold each short heading-like paragraph into the paragraph after it, so no passage is a bare heading."""
    out: list[str] = []
    pending = ""
    for text in paragraphs:
        if count_words(text) <= 12 and not text.rstrip().endswith((".", "!", "?", ":", '"', "”")):
            pending = f"{pending}\n{text}".strip() if pending else text
            continue
        out.append(f"{pending}\n{text}" if pending else text)
        pending = ""
    return out


def english_ratio(text: str) -> float:
    """Return the share of word tokens that are common English function words."""
    words = [w.lower() for w in _WORD.findall(text)]
    return sum(w in _ENGLISH for w in words) / max(len(words), 1)


def reject_body(title: str, paragraphs: list[str], language: str | None) -> str | None:
    """Return why a cleaned page is not a usable document, or None when it is."""
    text = "\n".join(paragraphs)
    words = count_words(text)
    if language and not language.lower().startswith("en"):
        return "not_english"
    if _BOT_WALL.search(title) or (words < 600 and _BOT_WALL.search(text)):
        return "bot_wall"
    if _PAYWALL.search(text):
        return "paywall"
    if _INJECTION.search(text) or _INJECTION.search(title):
        return "injection_text"
    if words < MIN_WORDS:
        return "too_short"
    if words > MAX_WORDS:
        return "too_long"
    if english_ratio(text) < 0.22:
        return "not_english"
    prose_words = sum(count_words(p) for p in paragraphs if count_words(p) >= 25)
    if len(paragraphs) < 5 or prose_words / words < 0.6:
        return "index_like"
    return None


def _parse_date(value: str) -> date | None:
    iso = _ISO_DATE.search(value)
    if iso:
        try:
            return date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
        except ValueError:
            return None
    try:
        parsed = date_parser.parse(value, fuzzy=True, default=datetime(2000, 1, 1))
    except (ValueError, OverflowError):
        return None
    return parsed.date() if parsed.year >= 2001 else None


def resolve_published(metadata: dict, paragraphs: list[str], search_date: str | None, today: date):
    """Return (published date, source) from page metadata, the search engine's date, or the body's top; else None."""
    lowered = {str(k).lower(): v for k, v in metadata.items()}
    for key in _DATE_KEYS:
        value = lowered.get(key)
        if isinstance(value, list):
            value = value[0] if value else None
        if value:
            parsed = _parse_date(str(value))
            if parsed:
                return parsed, f"metadata:{key}"
    if search_date:
        relative = _RELATIVE_DATE.search(search_date)
        if relative:
            n, unit = int(relative.group(1)), relative.group(2).lower()
            days = {"minute": 0, "hour": 0, "day": n, "week": 7 * n, "month": 30 * n}[unit]
            return today - timedelta(days=days), "search:relative"
        parsed = _parse_date(search_date)
        if parsed:
            return parsed, "search:absolute"
    top = " ".join(paragraphs)[:1200]
    match = _TEXT_DATE.search(top)
    if match:
        parsed = _parse_date(match.group(0))
        if parsed:
            return parsed, "body_text"
    return None, "none"


def text_years(text: str) -> set[int]:
    """Return the years 2000-2099 a text names."""
    return {int(y) for y in _YEAR.findall(text)}


def is_fresh(title: str, passages: list[str], url: str, fresh_year: int = FRESH_YEAR) -> bool:
    """Return whether a page's own words allow it to be recent: its URL path names `fresh_year` or later, or its title
    and text name no year, or at least one of `fresh_year` or later. A page naming only earlier years is old content
    under a new date. An earlier year in a URL proves nothing ("2000-year-old" slugs, case names), so only a recent
    one counts."""
    if any(y >= fresh_year for y in text_years(urlsplit(url).path)):
        return True
    years = text_years("\n".join([title, *passages]))
    return not years or max(years) >= fresh_year


def split_passages(paragraphs: list[str]) -> list[str]:
    """Group paragraphs into passages of about 60-150 words; a paragraph over 150 words splits at sentences."""
    units: list[str] = []
    for paragraph in paragraphs:
        if count_words(paragraph) <= PASSAGE_MAX_WORDS:
            units.append(paragraph)
            continue
        chunk: list[str] = []
        for sentence in _SENTENCE.split(paragraph):
            if chunk and count_words(" ".join([*chunk, sentence])) > PASSAGE_MAX_WORDS:
                units.append(" ".join(chunk))
                chunk = []
            chunk.append(sentence)
        if chunk:
            units.append(" ".join(chunk))
    passages: list[str] = []
    current: list[str] = []
    for unit in units:
        held, adding = count_words("\n".join(current)), count_words(unit)
        over = held + adding > PASSAGE_MAX_WORDS
        if (
            current
            and over
            and (held >= PASSAGE_MIN_WORDS or (held >= 30 and held + adding > 1.4 * PASSAGE_MAX_WORDS))
        ):
            passages.append("\n".join(current))
            current = []
        current.append(unit)
    if current:
        tail = "\n".join(current)
        if passages and count_words(tail) < PASSAGE_MIN_WORDS / 2:
            passages[-1] = f"{passages[-1]}\n{tail}"
        else:
            passages.append(tail)
    return passages
