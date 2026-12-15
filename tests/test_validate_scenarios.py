"""Проверка benchmark/scenarios.csv скриптом scripts/validate_scenarios.py: файл не должен содержать ошибок."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_scenarios.py"), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def test_current_scenarios_have_no_errors():
    res = run(str(ROOT / "benchmark" / "scenarios.csv"))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "ошибок нет" in res.stdout


def test_validator_catches_duplicate_and_broken_chunk(tmp_path):
    header = "id,question,category,in_kb,reference_answer_or_criteria,expected_doc_id,expected_chunk_ids\n"
    rows = (
        "q1,Где смотреть расписание?,area_schedule,yes,Сервис расписания,sch-0002,sch-0002-01\n"
        "q2,Где смотреть расписание?,paraphrase,yes,Сервис расписания,sch-0002,sch-0002-01\n"
        "q3,Любой вопрос,area_campus,yes,Эталон,camp-0002,nope-9999-01\n"
    )
    path = tmp_path / "bad.csv"
    path.write_text(header + rows, encoding="utf-8")
    res = run(str(path))
    assert res.returncode == 1
    assert "одинаковые вопросы" in res.stdout and "nope-9999-01" in res.stdout


def test_draft_q066_is_not_near_duplicate_of_q008():
    """Черновик 100 сценариев: новая формулировка q066 (согласована 15.12) не почти-дубль q008."""
    import csv

    draft = ROOT / "benchmark" / "scenarios_100_draft_2026-12-13.csv"
    with draft.open(encoding="utf-8", newline="") as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    assert rows["q066"]["question"] == "Подразделением какого института является кафедра лингвистики и перевода?"
    assert rows["q066"]["expected_chunk_ids"] == rows["q008"]["expected_chunk_ids"] == "struct-0001-02"

    res = run(str(draft))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "ошибок нет" in res.stdout
    assert "q008 и q066: почти дубли" not in res.stdout
