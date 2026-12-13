"""Тесты скриптов QA: scripts/run_benchmark.py и scripts/calc_metrics.py.

Проверяем на заглушке answer() и на настоящих сценариях benchmark/scenarios.csv:
оба скрипта отрабатывают без ошибок и дают столько строк, сколько сценариев в файле
(на 2026-12-13 в main 41 сценарий, q001–q041), scenarios.csv не меняется,
прошлые результаты не перезаписываются.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ROOT / "benchmark" / "scenarios.csv"


def scenario_rows() -> list[dict[str, str]]:
    """Сценарии из текущего benchmark/scenarios.csv: число строк в файле растёт (40 -> 41 -> 100+)."""
    return read_rows(SCENARIOS)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


run_benchmark = load_script("run_benchmark")
calc_metrics = load_script("calc_metrics")


def read_rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8"), newline="")))


def test_run_benchmark_on_stub_all_scenarios(tmp_path, capsys):
    before = SCENARIOS.read_bytes()
    code = run_benchmark.main(["--scenarios", str(SCENARIOS), "--out-dir", str(tmp_path)])
    out = capsys.readouterr().out

    assert code == 0, out
    results = sorted(tmp_path.glob("results_*.csv"))
    metas = sorted(tmp_path.glob("results_*.json"))
    assert len(results) == 1 and len(metas) == 1

    expected = scenario_rows()
    rows = read_rows(results[0])
    assert len(rows) == len(expected)
    assert [r["id"] for r in rows] == [r["id"] for r in expected]
    # колонки те же, что в scenarios.csv
    assert list(rows[0].keys()) == list(read_rows(SCENARIOS)[0].keys())
    # колонки прогона заполнены, разметка пустая
    assert all(r["bot_answer"] for r in rows)
    assert all(r["refused"] in ("true", "false") for r in rows)
    for col in ("correct", "faithful", "hallucination", "refusal_ok"):
        assert all(r[col] == "" for r in rows)
    # переводы строк как в исходнике (CRLF)
    assert results[0].read_bytes().count(b"\r\n") == results[0].read_bytes().count(b"\n")

    meta = json.loads(metas[0].read_text(encoding="utf-8"))
    for key in ("kb_version", "top_k", "relevance_threshold", "llm_model", "git_commit"):
        assert key in meta
    assert meta["scenarios_count"] == len(expected) and meta["errors_count"] == 0
    assert len(meta["questions"]) == len(expected)
    assert SCENARIOS.read_bytes() == before


def test_run_benchmark_does_not_overwrite(tmp_path):
    assert run_benchmark.main(["--out-dir", str(tmp_path)]) == 0
    first = sorted(tmp_path.glob("results_*.csv"))[0]
    first_bytes = first.read_bytes()
    assert run_benchmark.main(["--out-dir", str(tmp_path)]) == 0
    files = sorted(p.name for p in tmp_path.glob("results_*.csv"))
    assert len(files) == 2
    assert files[1].endswith("_2.csv")
    assert first.read_bytes() == first_bytes


def test_run_benchmark_survives_answer_exception(tmp_path, monkeypatch):
    import src.assistant

    real_answer = src.assistant.answer

    def flaky(question: str):
        if "адрес" in question.lower():
            raise RuntimeError("тестовый сбой")
        return real_answer(question)

    monkeypatch.setattr(src.assistant, "answer", flaky)
    csv_path, json_path, meta = run_benchmark.run(SCENARIOS, tmp_path)
    rows = read_rows(csv_path)
    assert len(rows) == len(scenario_rows())
    assert meta["errors_count"] >= 1
    failed = [q["id"] for q in meta["questions"] if q["error"]]
    by_id = {r["id"]: r for r in rows}
    for qid in failed:
        assert by_id[qid]["refused"] == ""  # сбой - не отказ


def test_retrieved_ordered_by_rank():
    retrieved = [
        {"chunk_id": "b", "score": 0.5, "rank": 2},
        {"chunk_id": "a", "score": 0.9, "rank": 1},
        {"chunk_id": "c", "score": 0.1, "rank": 3},
    ]
    assert run_benchmark.ordered_chunk_ids(retrieved) == ["a", "b", "c"]


def make_fake_results(tmp_path: Path) -> Path:
    """Мини-прогон с «настоящим» поиском: проверяем формулы HitRate/MRR и отказы."""
    fieldnames = list(read_rows(SCENARIOS)[0].keys())
    rows = [
        # нужный фрагмент на 1 месте
        dict(id="t1", in_kb="yes", expected_chunk_ids="a-01", retrieved_chunk_ids="a-01;b-01", bot_answer="ответ",
             refused="false", correct="yes", faithful="yes", hallucination="no", refusal_ok="yes"),
        # нужный фрагмент на 3 месте
        dict(id="t2", in_kb="yes", expected_chunk_ids="c-01", retrieved_chunk_ids="a-01;b-01;c-01", bot_answer="ответ",
             refused="false", correct="no", faithful="no", hallucination="yes", refusal_ok="yes"),
        # нужного нет, бот отказал (ложный отказ)
        dict(id="t3", in_kb="yes", expected_chunk_ids="d-01", retrieved_chunk_ids="a-01;d-01", bot_answer="нет данных",
             refused="true", correct="no", faithful="", hallucination="no", refusal_ok="no"),
        # нет в базе, бот отказал (правильный отказ)
        dict(id="t4", in_kb="no", expected_chunk_ids="", retrieved_chunk_ids="a-01", bot_answer="нет данных",
             refused="true", correct="", faithful="", hallucination="no", refusal_ok="yes"),
        # нет в базе, бот ответил
        dict(id="t5", in_kb="no", expected_chunk_ids="", retrieved_chunk_ids="a-01", bot_answer="выдумка",
             refused="false", correct="", faithful="", hallucination="yes", refusal_ok="no"),
    ]
    path = tmp_path / "results_test_2026-12-09.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    meta = {
        "top_k": 5,
        "questions": [
            {"id": "t1", "context_chunk_ids": ["a-01"], "error": None},
            {"id": "t2", "context_chunk_ids": ["a-01"], "error": None},
            {"id": "t3", "context_chunk_ids": [], "error": None},
        ],
    }
    path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def test_calc_metrics_on_stub_results(tmp_path, capsys):
    assert run_benchmark.main(["--out-dir", str(tmp_path)]) == 0
    results = sorted(tmp_path.glob("results_*.csv"))[0]
    code = calc_metrics.main([str(results)])
    out = capsys.readouterr().out
    assert code == 0, out
    scenarios = scenario_rows()
    n_retrieval = sum(1 for r in scenarios if r["in_kb"].strip().lower() == "yes" and r["expected_chunk_ids"].strip())
    n_yes = sum(1 for r in scenarios if r["in_kb"].strip().lower() == "yes")
    n_no = sum(1 for r in scenarios if r["in_kb"].strip().lower() == "no")
    assert f"строк: {len(scenarios)}" in out
    # заглушка answer() ничего не находит: HitRate = 0 из всех вопросов выборки поиска
    assert f"HitRate@5: 0.0000 (0/{n_retrieval})" in out
    assert "MRR@5:" in out
    assert f"правильные отказы (in_kb=no, refused=true): 0.0000 (0/{n_no})" in out
    assert f"ложные отказы     (in_kb=yes, refused=true): 0.0000 (0/{n_yes})" in out
    assert "n/a" in out


def test_calc_metrics_formulas(tmp_path, capsys):
    path = make_fake_results(tmp_path)
    assert calc_metrics.main([str(path)]) == 0
    out = capsys.readouterr().out
    # t1 hit на 1 месте (1), t2 на 3 месте (1/3), t3 hit на 2 месте (1) -> 3/3 и (1+1/3+1/2)/3
    assert "HitRate@5: 1.0000 (3/3)" in out
    assert f"MRR@5:     {(1 + 1 / 3 + 0.5) / 3:.4f}" in out
    assert "правильные отказы (in_kb=no, refused=true): 0.5000 (1/2)" in out
    assert "ложные отказы     (in_kb=yes, refused=true): 0.3333 (1/3)" in out
    assert "correct (in_kb=yes)                  : 0.3333 (1/3)" in out
    assert "hallucination (in_kb=no)             : 0.5000 (1/2)" in out
    # разбор ошибок: t2 - найден, но не использован; t3 - порог слишком жёсткий?
    assert "t2: найден, но не использован" in out
    assert "t3: порог слишком жёсткий?" in out


def test_calc_metrics_andrei_three_rows(tmp_path, capsys):
    """Тест Андрея (10.12): три строки - правильный фрагмент на 1-м месте, на 3-м и не найден.

    Ожидаем HitRate@5 = 2/3 ≈ 0,667 и MRR@5 = (1 + 1/3 + 0) / 3 ≈ 0,444.
    """
    fieldnames = list(read_rows(SCENARIOS)[0].keys())
    rows = [
        # правильный фрагмент на 1 месте -> hit, 1/1
        dict(id="a1", in_kb="yes", expected_chunk_ids="a-01", retrieved_chunk_ids="a-01;b-01;c-01;d-01;e-01",
             bot_answer="ответ", refused="false"),
        # правильный фрагмент на 3 месте -> hit, 1/3
        dict(id="a2", in_kb="yes", expected_chunk_ids="c-01", retrieved_chunk_ids="a-01;b-01;c-01;d-01;e-01",
             bot_answer="ответ", refused="false"),
        # правильного фрагмента в top-5 нет -> промах, 0
        dict(id="a3", in_kb="yes", expected_chunk_ids="z-01", retrieved_chunk_ids="a-01;b-01;c-01;d-01;e-01",
             bot_answer="ответ", refused="false"),
    ]
    path = tmp_path / "results_test_andrei.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    assert calc_metrics.main([str(path), "--k", "5"]) == 0
    out = capsys.readouterr().out
    assert "строк: 3" in out
    assert "HitRate@5: 0.6667 (2/3)" in out
    assert f"MRR@5:     {(1 + 1 / 3 + 0) / 3:.4f} " in out  # 0.4444
    assert abs(2 / 3 - 0.667) < 0.001 and abs((1 + 1 / 3 + 0) / 3 - 0.444) < 0.001


def test_calc_metrics_missing_file(tmp_path, capsys):
    assert calc_metrics.main([str(tmp_path / "нет.csv")]) == 1
