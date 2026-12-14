"""Static QA for the authored benchmark dataset.

This validates dataset structure and links to the frozen knowledge-base snapshot.
It does not certify factual correctness or replace review against primary sources.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENARIOS = ROOT / "benchmark" / "scenarios.csv"
DEFAULT_CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
REQUIRED_COLUMNS = {
    "id", "question", "category", "in_kb", "reference_answer_or_criteria",
    "expected_doc_id", "expected_chunk_ids", "retrieved_chunk_ids", "bot_answer",
    "refused", "correct", "faithful", "hallucination", "refusal_ok", "notes",
}
AREAS = {
    "structure", "staff", "campus", "schedule", "study_process",
    "documents", "stipendii", "practice_career", "services", "student_life",
}
ANSWERED_CATEGORIES = {"paraphrase", "needs_chunk_search", "ambiguous"}
NO_ANSWER_CATEGORIES = {"not_in_kb", "off_topic", "insufficient_or_conflict"}
RESULT_COLUMNS = {
    "retrieved_chunk_ids", "bot_answer", "refused", "correct",
    "faithful", "hallucination", "refusal_ok",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV не содержит заголовок")
        missing = REQUIRED_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"{path}: отсутствуют колонки: {', '.join(sorted(missing))}")
        return list(reader)


def read_chunks(path: Path) -> dict[str, str]:
    chunks: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: некорректный JSON: {exc}") from exc
            chunk_id, doc_id = chunk.get("chunk_id"), chunk.get("doc_id")
            if not chunk_id or not doc_id:
                raise ValueError(f"{path}:{line_no}: отсутствует chunk_id или doc_id")
            if chunk_id in chunks:
                raise ValueError(f"{path}:{line_no}: повторный chunk_id {chunk_id}")
            chunks[chunk_id] = doc_id
    if not chunks:
        raise ValueError(f"{path}: база чанков пуста")
    return chunks


def validate(
    scenarios_path: Path = DEFAULT_SCENARIOS,
    chunks_path: Path = DEFAULT_CHUNKS,
    min_scenarios: int = 100,
) -> tuple[list[str], Counter[str], int, int]:
    errors: list[str] = []
    rows = read_rows(scenarios_path)
    chunk_docs = read_chunks(chunks_path)
    counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    answered = unanswered = 0

    if len(rows) < min_scenarios:
        errors.append(f"Сценариев {len(rows)}, требуется не менее {min_scenarios}")

    for line_no, row in enumerate(rows, 2):
        sid = (row.get("id") or "").strip()
        question = " ".join((row.get("question") or "").split()).casefold()
        category = (row.get("category") or "").strip()
        in_kb = (row.get("in_kb") or "").strip().lower()
        counts[category] += 1

        def fail(message: str) -> None:
            errors.append(f"{scenarios_path.name}:{line_no} [{sid or 'без id'}]: {message}")

        if not sid:
            fail("пустой id")
        elif sid in seen_ids:
            fail(f"повторный id {sid}")
        seen_ids.add(sid)

        if not question:
            fail("пустой вопрос")
        elif question in seen_questions:
            fail("дублирующийся вопрос")
        seen_questions.add(question)

        if not (row.get("reference_answer_or_criteria") or "").strip():
            fail("пустой эталон/критерии")

        if category.startswith("area_"):
            area = category.removeprefix("area_")
            if area not in AREAS:
                fail(f"неизвестная тематическая область: {area}")
            if in_kb != "yes":
                fail("сценарий area_* должен иметь in_kb=yes")
        elif category in ANSWERED_CATEGORIES:
            if in_kb != "yes":
                fail(f"категория {category} должна иметь in_kb=yes")
        elif category in NO_ANSWER_CATEGORIES:
            if in_kb != "no":
                fail(f"категория {category} должна иметь in_kb=no")
        else:
            fail(f"неизвестная категория: {category}")

        ids = [part.strip() for part in (row.get("expected_chunk_ids") or "").split(";") if part.strip()]
        if in_kb == "yes":
            answered += 1
            if not ids:
                fail("in_kb=yes, но expected_chunk_ids пуст")
        elif in_kb == "no":
            unanswered += 1
            if ids:
                fail("in_kb=no, но expected_chunk_ids не пуст")
            if not (row.get("notes") or "").strip():
                fail("для in_kb=no нужно пояснение, где проверялось отсутствие ответа")
        else:
            fail("in_kb должен быть yes или no")

        for chunk_id in ids:
            if chunk_id not in chunk_docs:
                fail(f"ожидаемый чанк не найден в базе: {chunk_id}")

        expected_doc = (row.get("expected_doc_id") or "").strip()
        if expected_doc and ids and not any(chunk_docs.get(chunk_id) == expected_doc for chunk_id in ids):
            fail(f"expected_doc_id={expected_doc} не соответствует expected_chunk_ids")

        for column in RESULT_COLUMNS:
            if (row.get(column) or "").strip():
                fail(f"исходный сценарий уже содержит поле результата {column}; очистите его перед прогоном")

    for area in sorted(AREAS):
        count = counts[f"area_{area}"]
        if count < 4:
            errors.append(f"Область {area}: {count} прямых сценариев, требуется не менее 4")

    return errors, counts, answered, unanswered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка структуры benchmark и ссылок на чанки")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--min-scenarios", type=int, default=100)
    args = parser.parse_args(argv)

    try:
        errors, counts, answered, unanswered = validate(
            args.scenarios.resolve(), args.chunks.resolve(), args.min_scenarios
        )
    except (OSError, ValueError) as exc:
        print(f"Проверка не выполнена: {exc}", file=sys.stderr)
        return 1

    print(f"Сценариев: {sum(counts.values())}; с ответом в базе: {answered}; без полного ответа: {unanswered}")
    for category, count in sorted(counts.items()):
        print(f"  {category}: {count}")
    if errors:
        print(f"Ошибок проверки: {len(errors)}", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print("Структура benchmark и ссылки на чанки корректны.")
    print("Внимание: это автоматическая проверка, не экспертная сверка фактов с первичными источниками.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
