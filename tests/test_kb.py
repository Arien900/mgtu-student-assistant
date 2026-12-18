"""Проверки базы знаний v0.2: формат фрагментов по docs/03_architecture.md."""
import csv
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
SOURCES = ROOT / "data" / "sources.csv"
FACTS = ROOT / "docs" / "kb_facts_for_qa.md"

FIELDS = {
    "chunk_id", "doc_id", "text", "title", "source_url", "area",
    "accessed_date", "published_date", "updated_date", "status", "kb_version",
}
AREAS = {
    "structure", "staff", "campus", "schedule", "study_process",
    "documents", "stipendii", "practice_career", "services", "student_life",
}


@pytest.fixture(scope="module")
def chunks():
    with CHUNKS.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_fields_and_values(chunks):
    assert chunks, "chunks.jsonl пустой"
    for c in chunks:
        assert set(c) == FIELDS, c["chunk_id"]
        assert c["area"] in AREAS, c["chunk_id"]
        assert c["status"] == "actual", c["chunk_id"]
        assert c["kb_version"] == "v0.2", c["chunk_id"]
        assert c["text"].strip() and c["title"].strip(), c["chunk_id"]
        assert c["source_url"].startswith("https://"), c["chunk_id"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", c["accessed_date"]), c["chunk_id"]
        for field in ("published_date", "updated_date"):
            assert c[field] == "" or re.fullmatch(r"\d{4}-\d{2}-\d{2}", c[field]), (c["chunk_id"], field)
        assert c["chunk_id"].startswith(c["doc_id"] + "-"), c["chunk_id"]


def test_ids_and_texts_unique(chunks):
    ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"].casefold() for c in chunks]
    assert len(ids) == len(set(ids))
    assert len(texts) == len(set(texts))


def test_chunks_match_registry(chunks):
    with SOURCES.open(encoding="utf-8-sig", newline="") as fh:
        registry = {row["doc_id"]: row for row in csv.DictReader(fh)}
    for c in chunks:
        row = registry[c["doc_id"]]
        assert row["status"] == "actual" and row["local_path"], c["chunk_id"]
        assert (ROOT / row["local_path"]).exists(), c["chunk_id"]
        for key in ("area", "title", "source_url", "accessed_date", "published_date", "updated_date"):
            assert c[key] == row[key], (c["chunk_id"], key)


def test_facts_reference_existing_chunks(chunks):
    known = {c["chunk_id"] for c in chunks}
    used = set(re.findall(r"`([a-z]+-\d{4}-\d{2})`", FACTS.read_text(encoding="utf-8")))
    assert used, "в kb_facts_for_qa.md нет идентификаторов"
    assert used <= known, sorted(used - known)


def test_rebuild_is_identical():
    import importlib.util

    spec = importlib.util.spec_from_file_location("build_kb", ROOT / "scripts" / "build_kb.py")
    build_kb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_kb)
    rebuilt = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in build_kb.build_chunks())
    assert rebuilt == CHUNKS.read_text(encoding="utf-8")


def test_kb_version_is_consistent():
    """Версия в сборке, в настройках по умолчанию и в .env.example должна совпадать."""
    build = re.search(r'KB_VERSION = "([^"]+)"', (ROOT / "scripts" / "build_kb.py").read_text(encoding="utf-8")).group(1)
    config = re.search(r'getenv\("KB_VERSION", "([^"]+)"', (ROOT / "src" / "config.py").read_text(encoding="utf-8")).group(1)
    env = re.search(r"^KB_VERSION=(\S+)", (ROOT / ".env.example").read_text(encoding="utf-8"), re.M).group(1)
    assert build == config == env, (build, config, env)



def test_coverage_v02_preserves_questions_and_evidence(chunks):
    from collections import Counter

    def rows(version):
        with (ROOT / "benchmark" / f"independent_questions_{version}.csv").open(encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    previous, current = rows("v0.1"), rows("v0.2")
    assert len(current) == 50
    assert [(r["id"], r["area"], r["question"]) for r in previous] == [
        (r["id"], r["area"], r["question"]) for r in current
    ]
    assert Counter(r["answer_in_kb"] for r in current) == {"полностью": 34, "частично": 7, "нет": 9}
    known = {c["chunk_id"] for c in chunks}
    for row in current:
        evidence = set(filter(None, row["evidence_chunk_ids"].split(";")))
        assert bool(evidence) == (row["answer_in_kb"] != "нет")
        assert evidence <= known and row["notes"].strip()
