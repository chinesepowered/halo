"""fresh_items.py with no network: the plan a dry run prints, its arguments, where each key comes from, how a re-run
resumes, and the in-process steps that drop published documents and pick the final items.

Run: python -m pytest competition/grounded/test_fresh_items.py
"""

import json
import shlex
import socket
import subprocess
import sys
from pathlib import Path

import fresh_items
import pytest
from documents import normalize_url
from jsonl import read_jsonl, write_jsonl
from teacher_client import SERVICES

WINDOW = ["--from", "2026-12-14", "--to", "2026-12-15"]
KEY_VARIABLES = ("FIRECRAWL_API_KEY", "NEBIUS_API_KEY", "BASETEN_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY")
CHAIN = [
    "crawl.py",
    "split.py",
    "make_items.py",
    "make_items.py",
    "verify_items.py",
    "verify_items.py",
    "filter_stale.py",
    "add_answer_variants.py",
    "add_answer_variants.py",
    "check_overlap.py",
    "check_overlap.py",
    "qa_report.py",
    "validate_items.py",
]


@pytest.fixture
def offline(monkeypatch):
    """No socket connects, no script starts and no key is in the environment."""

    def refuse(*args, **kwargs):
        raise AssertionError("fresh_items.py reached for the network or a script")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(fresh_items, "hf_hub_download", refuse)
    monkeypatch.setattr(fresh_items, "HfApi", refuse)
    for name in KEY_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def _plan(monkeypatch, capsys, out: Path, *flags: str) -> list[str]:
    monkeypatch.setattr(sys, "argv", ["fresh_items.py", *WINDOW, "--out", str(out), *flags, "--dry-run"])
    fresh_items.main()
    return capsys.readouterr().out.splitlines()


def _runs(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Each command of a printed plan, in order: what pipes into it, and its words."""
    runs = []
    for line in lines:
        if not line.startswith("#"):
            feed, _, command = line.rpartition(" | ")
            runs.append((feed, shlex.split(command)))
    return runs


def _script(words: list[str]) -> str:
    return next(Path(word).name for word in words if word.endswith(".py"))


def _after(words: list[str], flag: str) -> list[str]:
    """The values that follow ``flag`` up to the next flag."""
    start = words.index(flag) + 1
    end = next((i for i in range(start, len(words)) if words[i].startswith("--")), len(words))
    return words[start:end]


def _by_script(lines: list[str]) -> dict[str, list[tuple[str, list[str]]]]:
    runs: dict[str, list[tuple[str, list[str]]]] = {}
    for feed, words in _runs(lines):
        runs.setdefault(_script(words), []).append((feed, words))
    return runs


def test_the_dry_run_plans_the_recorded_chain_and_touches_nothing(tmp_path, monkeypatch, capsys, offline):
    out = tmp_path / "fresh"

    lines = _plan(monkeypatch, capsys, out)

    assert [_script(words) for _, words in _runs(lines)] == CHAIN
    assert all(words[0] == sys.executable for _, words in _runs(lines))
    runs = _by_script(lines)
    _, crawl = runs["crawl.py"][0]
    assert _after(crawl, "--pass-name") == ["eval"] and _after(crawl, "--out-dir") == [str(out / "crawl")]
    assert _after(crawl, "--search-from") == _after(crawl, "--accept-from") == ["2026-12-14"]
    assert _after(crawl, "--search-to") == ["2026-12-15"] and _after(crawl, "--max-scrapes") == ["100"]
    published = out / "published"
    assert _after(crawl, "--exclude") == [str(published / name) for name in fresh_items.PUBLISHED_DOCUMENTS]
    assert "--queries" not in crawl and "--per-query" not in crawl and "--token-cap" not in crawl
    assert _after(runs["split.py"][0][1], "--splits") == ["eval", "hard_eval"]
    for (_, make), split, budget in zip(runs["make_items.py"], ["eval", "hard_eval"], ["6000", "10000"], strict=True):
        assert _after(make, "--split") == [split] and _after(make, "--ledger") == [str(out / "usage.jsonl")]
        assert _after(make, "--service") == ["nebius"] and _after(make, "--teacher") == ["zai-org/GLM-5.3"]
        assert _after(make, "--max-tokens") == [budget]
        assert json.loads(_after(make, "--params")[0]) == {"reasoning_effort": "low"}
    for (_, verify), split, share in zip(runs["verify_items.py"], ["eval", "hard_eval"], ["0.25", "0.3"], strict=True):
        assert _after(verify, "--split") == [split] and _after(verify, "--unanswerable-share") == [share]
        assert _after(verify, "--verifier-service") == ["openrouter"]
        assert _after(verify, "--verifier") == ["openai/gpt-4.1-mini"]
    for _, add in runs["add_answer_variants.py"]:
        assert _after(add, "--service") == ["nebius"] and _after(add, "--teacher") == ["zai-org/GLM-5.3"]
    published_items = [str(published / name) for name in fresh_items.PUBLISHED_ITEMS]
    candidates, final = (words for _, words in runs["check_overlap.py"])
    assert _after(candidates, "--train") == _after(final, "--train") == published_items
    assert _after(candidates, "--heldout") == [
        str(out / "items_eval_final_variants.jsonl"),
        str(out / "items_hard_eval_final_variants.jsonl"),
    ]
    assert _after(final, "--heldout") == [str(out / "fresh_items.jsonl")]
    assert _after(runs["qa_report.py"][0][1], "--train") == published_items
    assert runs["validate_items.py"][0][1][-1] == str(out / "fresh_items.jsonl")
    assert not out.exists()


def test_keys_from_the_environment_reach_the_scripts_unshown(tmp_path, monkeypatch, capsys, offline):
    secrets = {name: f"{name.lower()}-value-71" for name in KEY_VARIABLES}
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)

    lines = _plan(monkeypatch, capsys, tmp_path / "fresh", "--service", "baseten")

    assert not any(value in line for value in secrets.values() for line in lines)
    assert not any(line.startswith("# no key") for line in lines)
    runs = _by_script(lines)
    feed, crawl = runs["crawl.py"][0]
    assert feed == "" and crawl[0] != "env" and "--key-file" not in crawl
    for script, variable in [
        ("make_items.py", "BASETEN_API_KEY"),
        ("add_answer_variants.py", "BASETEN_API_KEY"),
        ("verify_items.py", "OPENROUTER_API_KEY"),
    ]:
        for feed, words in runs[script]:
            assert feed == f"printenv {variable}" and _after(words, "--key-file") == ["/dev/stdin"]
    assert all("--key-file" not in words for script in ("split.py", "check_overlap.py") for _, words in runs[script])
    assert all(
        "--params" not in words and _after(words, "--service") == ["baseten"] for _, words in runs["make_items.py"]
    )


def test_key_files_win_over_the_environment(tmp_path, monkeypatch, capsys, offline):
    files = {flag: tmp_path / flag for flag in ("firecrawl", "teacher", "verifier")}
    for path in files.values():
        path.write_text("not read by a dry run\n")
    for name in KEY_VARIABLES:
        monkeypatch.setenv(name, f"{name.lower()}-value-71")
    flags = [arg for flag, path in files.items() for arg in (f"--{flag}-key-file", str(path))]

    runs = _by_script(_plan(monkeypatch, capsys, tmp_path / "fresh", *flags))

    feed, crawl = runs["crawl.py"][0]
    assert feed == "" and crawl[:3] == ["env", "-u", "FIRECRAWL_API_KEY"]
    assert _after(crawl, "--key-file") == [str(files["firecrawl"])]
    for script, key in [
        ("make_items.py", "teacher"),
        ("add_answer_variants.py", "teacher"),
        ("verify_items.py", "verifier"),
    ]:
        assert all(feed == "" and _after(words, "--key-file") == [str(files[key])] for feed, words in runs[script])


@pytest.mark.parametrize(
    ("flags", "variable", "other"),
    [
        ([], "OPENROUTER_API_KEY", "OPENAI_API_KEY"),
        (["--verifier-service", "openai"], "OPENAI_API_KEY", "OPENROUTER_API_KEY"),
    ],
)
def test_a_missing_key_is_named_in_the_plan_and_stops_a_run(
    tmp_path, monkeypatch, capsys, offline, flags, variable, other
):
    out = tmp_path / "fresh"
    lines = _plan(monkeypatch, capsys, out, *flags)
    assert lines[:3] == [
        "# no key yet: pass --firecrawl-key-file or set FIRECRAWL_API_KEY",
        "# no key yet: pass --teacher-key-file or set NEBIUS_API_KEY",
        f"# no key yet: pass --verifier-key-file or set {variable}",
    ]
    # The other verifier service's key is never sent in its place.
    for name in ("FIRECRAWL_API_KEY", "NEBIUS_API_KEY", other):
        monkeypatch.setenv(name, f"{name.lower()}-value-71")
    monkeypatch.setattr(sys, "argv", ["fresh_items.py", *WINDOW, "--out", str(out), *flags])

    with pytest.raises(SystemExit, match=f"no key: pass --verifier-key-file or set {variable}"):
        fresh_items.main()

    assert not out.exists()


@pytest.mark.parametrize(
    ("flags", "service", "model", "variable"),
    [
        ([], "openrouter", "openai/gpt-4.1-mini", "OPENROUTER_API_KEY"),
        (["--verifier-service", "openai"], "openai", "gpt-4.1-mini", "OPENAI_API_KEY"),
    ],
)
def test_the_verifier_runs_gpt_4_1_mini_on_its_service_with_that_service_key(
    tmp_path, monkeypatch, capsys, offline, flags, service, model, variable
):
    for name in KEY_VARIABLES:
        monkeypatch.setenv(name, f"{name.lower()}-value-71")

    runs = _by_script(_plan(monkeypatch, capsys, tmp_path / "fresh", *flags))

    assert len(runs["verify_items.py"]) == 2
    for feed, verify in runs["verify_items.py"]:
        assert _after(verify, "--verifier-service") == [service] and _after(verify, "--verifier") == [model]
        assert feed == f"printenv {variable}" and _after(verify, "--key-file") == ["/dev/stdin"]
    assert all(feed == "printenv NEBIUS_API_KEY" for feed, _ in runs["make_items.py"])
    assert set(fresh_items.VERIFIERS) <= set(SERVICES)


def test_a_key_file_that_is_not_there_is_refused(tmp_path, monkeypatch, capsys, offline):
    with pytest.raises(SystemExit, match="--teacher-key-file .* is not a file"):
        _plan(monkeypatch, capsys, tmp_path / "fresh", "--teacher-key-file", str(tmp_path / "missing"))


@pytest.mark.parametrize(
    "argv",
    [
        ["--from", "2026-12-15", "--to", "2026-12-14"],
        ["--from", "2026-12-32", "--to", "2026-12-14"],
        [*WINDOW, "--max-scrapes", "0"],
        [*WINDOW, "--hard-items", "-5"],
        [*WINDOW, "--service", "anthropic"],
        [*WINDOW, "--verifier-service", "baseten"],
        [*WINDOW, "--teacher-params", "low"],
        [*WINDOW, "--teacher-params", "[1]"],
        ["--to", "2026-12-15"],
    ],
)
def test_bad_arguments_stop_with_a_usage_error(tmp_path, monkeypatch, offline, argv):
    monkeypatch.setattr(sys, "argv", ["fresh_items.py", *argv, "--out", str(tmp_path / "fresh"), "--dry-run"])

    with pytest.raises(SystemExit) as exit_info:
        fresh_items.main()

    assert exit_info.value.code == 2


def test_optional_settings_reach_only_their_scripts(tmp_path, monkeypatch, capsys, offline):
    flags = ["--queries", "few.yaml", "--per-query", "5", "--max-scrapes", "20", "--token-cap", "400000"]
    flags += ["--teacher", "team/teacher-1", "--teacher-params", '{"top_p": 0.9}']
    flags += ["--standard-items", "12", "--hard-items", "8"]

    lines = _plan(monkeypatch, capsys, tmp_path / "fresh", *flags)

    runs = _by_script(lines)
    crawl = runs["crawl.py"][0][1]
    assert _after(crawl, "--queries") == ["few.yaml"] and _after(crawl, "--per-query") == ["5"]
    assert _after(crawl, "--max-scrapes") == ["20"]
    for script in ("make_items.py", "verify_items.py", "add_answer_variants.py"):
        assert all(_after(words, "--token-cap") == ["400000"] for _, words in runs[script])
    for script in ("crawl.py", "split.py", "check_overlap.py", "qa_report.py"):
        assert all("--token-cap" not in words for _, words in runs[script])
    assert all(_after(words, "--teacher") == ["team/teacher-1"] for _, words in runs["make_items.py"])
    assert all(json.loads(_after(words, "--params")[0]) == {"top_p": 0.9} for _, words in runs["make_items.py"])
    assert any("keep {'eval': 12, 'hard_eval': 8} items" in line for line in lines)


def _items(split: str, count: int, answerable: bool = True) -> list[dict]:
    tag = "a" if answerable else "u"
    return [
        {
            "id": f"{split}-{tag}{n}",
            "question": f"What is fact {tag}{n} of {split}?",
            "answerable": answerable,
            "kind": "single" if answerable else "unanswerable",
            "bundle_id": f"{split}-b{n}",
            "documents": [{"doc_id": f"doc-{split}-{tag}{n}", "url": f"https://news.example/{split}/{tag}{n}"}],
        }
        for n in range(count)
    ]


def test_a_rerun_keeps_built_bundles_and_current_variants(tmp_path, monkeypatch, capsys, offline):
    out = tmp_path / "fresh"
    out.mkdir()
    for split in ("eval", "hard_eval"):
        (out / f"bundles_{split}.jsonl").write_text("")
        write_jsonl(out / f"items_{split}_final.jsonl", _items(split, 2))
    write_jsonl(out / "items_eval_final_variants.jsonl", _items("eval", 2))
    write_jsonl(out / "items_hard_eval_final_variants.jsonl", _items("hard_eval", 1))

    lines = _plan(monkeypatch, capsys, out)

    scripts = [_script(words) for _, words in _runs(lines)]
    assert "split.py" not in scripts and scripts.count("add_answer_variants.py") == 1
    _, add = _by_script(lines)["add_answer_variants.py"][0]
    assert _after(add, "--out") == [str(out / "items_hard_eval_final_variants.jsonl")]
    assert f"# add_answer_variants.py: {out / 'items_eval_final_variants.jsonl'} already holds" in "\n".join(lines)


def test_a_rerun_with_another_window_is_refused(tmp_path, monkeypatch, capsys, offline):
    crawl = tmp_path / "fresh" / "crawl"
    crawl.mkdir(parents=True)
    (crawl / "crawl_log_eval.json").write_text(json.dumps({"search_window": ["2026-12-01", "2026-12-02"]}))

    with pytest.raises(SystemExit, match="holds a crawl of 2026-12-01 to 2026-12-02"):
        _plan(monkeypatch, capsys, tmp_path / "fresh")


def test_a_command_gets_its_key_on_stdin_and_loses_the_variable_it_must_not_read(monkeypatch):
    monkeypatch.setenv("FRESH_TEST_KEY", "stdin-value-71")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "firecrawl-value-71")
    reads = "import os, pathlib, sys; sys.exit(pathlib.Path('/dev/stdin').read_text() != os.environ['FRESH_TEST_KEY'])"
    hidden = "import os, sys; sys.exit('FIRECRAWL_API_KEY' in os.environ)"

    feed = fresh_items.Command((sys.executable, "-c", reads), stdin_env="FRESH_TEST_KEY")
    unset = fresh_items.Command((sys.executable, "-c", hidden), unset_env="FIRECRAWL_API_KEY")

    assert feed.run() == 0 and unset.run() == 0
    assert fresh_items.Command((sys.executable, "-c", hidden)).run() == 1
    assert feed.shell().startswith("printenv FRESH_TEST_KEY | ") and "stdin-value-71" not in feed.shell()
    assert unset.shell().startswith("env -u FIRECRAWL_API_KEY ")


def _doc(doc_id: str, title: str, words: str, url: str | None = None) -> dict:
    passages = [" ".join(f"{word}{n}" for word in words.split() for n in range(12)) for _ in range(3)]
    return {"doc_id": doc_id, "url": url or f"https://news.example/{doc_id}", "title": title, "passages": passages}


def test_crawled_documents_like_a_published_one_are_dropped_before_bundling(tmp_path):
    published = [
        _doc("p1", "Council passes budget", "budget council levy"),
        _doc("p2", "Storm closes port", "storm harbor ferry"),
        _doc("p3", "Library reopens", "library shelves reading"),
    ]
    for name, docs in zip(
        fresh_items.PUBLISHED_DOCUMENTS, [published[:1], published[1:2], published[2:]], strict=True
    ):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(tmp_path / name, docs)
    crawled = [
        _doc("c1", "Mayor opens bridge", "bridge mayor river"),
        _doc("c2", "Port reopens after storm", "storm harbor ferry"),
        _doc("c3", "Council passes budget", "orchard cider apple"),
        _doc("c4", "Tram line extended", "tram depot rails", url="https://news.example/p3"),
    ]
    (tmp_path / "crawl").mkdir()
    write_jsonl(tmp_path / "crawl" / "docs_eval.jsonl", crawled)

    fresh_items.drop_published_documents(tmp_path / "crawl", tmp_path / "kept", tmp_path)

    assert [doc["doc_id"] for doc in read_jsonl(tmp_path / "kept" / "docs_eval.jsonl")] == ["c1"]
    report = json.loads((tmp_path / "kept" / "filter_report.json").read_text())
    reasons = {drop["doc_id"]: drop["reason"].split(":")[0] for drop in report["dropped"]}
    assert reasons == {"c2": "repeats_heldout", "c3": "same_title_as", "c4": "same_url_as"}
    assert (report["crawled"], report["kept"]) == (4, 1)
    write_jsonl(tmp_path / "crawl" / "docs_eval.jsonl", crawled[1:])
    with pytest.raises(SystemExit, match="none of the 3 crawled documents is left"):
        fresh_items.drop_published_documents(tmp_path / "crawl", tmp_path / "kept", tmp_path)


def test_assemble_drops_what_the_audit_flags_and_keeps_the_recorded_mix(tmp_path):
    standard = _items("eval", 8) + _items("eval", 3, answerable=False)
    hard = _items("hard_eval", 4) + _items("hard_eval", 2, answerable=False)
    hard[0]["question"] = "WHAT is fact a5 of eval"
    write_jsonl(tmp_path / "items_eval_final_variants.jsonl", standard)
    write_jsonl(tmp_path / "items_hard_eval_final_variants.jsonl", hard)
    audit = {
        "similar_questions": [{"train": "t1", "heldout": "eval-a0", "cosine": 0.71}],
        "repeated_questions": ["  what is fact a1 of EVAL?"],
        "shared_doc_ids": ["doc-eval-a2"],
        "shared_urls": [normalize_url("https://www.news.example/eval/a3/")],
        "near_duplicates": [{"heldout": "doc-hard_eval-a1", "train": "doc-x", "jaccard": 0.3}],
    }
    (tmp_path / "overlap_candidates.json").write_text(json.dumps(audit))

    fresh_items.assemble(tmp_path, {"eval": 4, "hard_eval": 3})

    report = json.loads((tmp_path / "fresh_items.report.json").read_text())
    assert report["dropped"] == {
        "eval-a0": "question_like_a_published_one",
        "eval-a1": "question_like_a_published_one",
        "eval-a2": "document_like_a_published_one",
        "eval-a3": "document_like_a_published_one",
        "hard_eval-a0": "repeats_question_of:eval-a5",
        "hard_eval-a1": "document_like_a_published_one",
    }
    items = read_jsonl(tmp_path / "fresh_items.jsonl")
    standard_ids, hard_ids = [item["id"] for item in items[:4]], [item["id"] for item in items[4:]]
    assert standard_ids == sorted(standard_ids) and all(i.startswith("eval-") for i in standard_ids)
    assert len(hard_ids) == 3 and all(i.startswith("hard_eval-") for i in hard_ids)
    assert not {*standard_ids, *hard_ids} & set(report["dropped"])
    assert [sum(not item["answerable"] for item in part) for part in (items[:4], items[4:])] == [1, 1]
    assert report["written"] == {"eval": 4, "hard_eval": 3} and report["verified"] == {"eval": 11, "hard_eval": 6}
    assert report["written_abstaining"] == 2 and report["documents"] == 7


def test_assemble_stops_when_no_item_is_left(tmp_path):
    for split in ("eval", "hard_eval"):
        write_jsonl(tmp_path / f"items_{split}_final_variants.jsonl", _items(split, 1))
    audit = {"similar_questions": [], "repeated_questions": [], "shared_doc_ids": [], "shared_urls": []}
    audit["near_duplicates"] = [{"heldout": "doc-eval-a0"}, {"heldout": "doc-hard_eval-a0"}]
    (tmp_path / "overlap_candidates.json").write_text(json.dumps(audit))

    with pytest.raises(SystemExit, match="no fresh item is left"):
        fresh_items.assemble(tmp_path, {"eval": 4, "hard_eval": 3})
