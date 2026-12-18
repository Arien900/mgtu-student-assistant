from __future__ import annotations

import csv
import json
from pathlib import Path

from scripts.validate_benchmark import validate

ROOT = Path(__file__).resolve().parent.parent


def test_main_benchmark_passes_static_validation():
    errors, counts, answered, unanswered = validate()
    assert errors == []
    assert sum(counts.values()) == 100
    assert answered == 76
    assert unanswered == 24
    assert sum(count for key, count in counts.items() if key.startswith("area_")) == 40


def test_validator_rejects_missing_chunk_and_unexplained_no_answer(tmp_path):
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text(json.dumps({"chunk_id": "known-01", "doc_id": "known"}) + "\n", encoding="utf-8")
    scenarios = tmp_path / "scenarios.csv"
    fields = [
        "id", "question", "category", "in_kb", "reference_answer_or_criteria",
        "expected_doc_id", "expected_chunk_ids", "retrieved_chunk_ids", "bot_answer",
        "refused", "correct", "faithful", "hallucination", "refusal_ok", "notes",
    ]
    rows = []
    for i, area in enumerate(
        ["structure", "staff", "campus", "schedule", "study_process",
         "documents", "stipendii", "practice_career", "services", "student_life"],
        1,
    ):
        rows.append({
            "id": f"a{i}", "question": f"Вопрос {i}", "category": f"area_{area}",
            "in_kb": "yes", "reference_answer_or_criteria": "Эталон",
            "expected_doc_id": "known", "expected_chunk_ids": "missing-01",
        })
    rows.append({
        "id": "n1", "question": "Чего нет?", "category": "not_in_kb",
        "in_kb": "no", "reference_answer_or_criteria": "Отказ",
        "expected_doc_id": "", "expected_chunk_ids": "", "notes": "",
    })
    with scenarios.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    errors, _, _, _ = validate(scenarios, chunks, min_scenarios=1)
    assert any("ожидаемый чанк не найден" in error for error in errors)
    assert any("пояснение, где проверялось" in error for error in errors)
