"""Тесты скриптов QA: scripts/run_benchmark.py и scripts/calc_metrics.py.

Проверяем на заглушке answer() и на настоящих сценариях benchmark/scenarios.csv:
оба скрипта отрабатывают без ошибок и дают столько строк, сколько сценариев в файле
(на 2026-12-14 в main 41 сценарий; черновик на 100 требует QA), scenarios.csv не меняется,
прошлые результаты не перезаписываются.
"""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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

FAKE_SETTINGS = SimpleNamespace(
    kb_version="v0.1",
    top_k=5,
    relevance_threshold=0.48,
    llm_model="test-llm",
    embedding_model="test-embeddings",
)


def fake_answer(question: str) -> dict:
    """Изолированный ответ для unit-тестов: не запускает Ollama и не строит RAG-индекс."""
    return {
        "answer": f"Тестовый ответ на вопрос: {question}",
        "refused": False,
        "sources": [],
        "retrieved": [],
        "context_chunk_ids": [],
        "error": None,
        "kb_version": "v0.1",
        "latency_ms": 1,
    }


def read_rows(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(path.read_bytes().decode("utf-8"), newline="")))


def test_run_benchmark_with_injected_answer_all_scenarios(tmp_path):
    before = SCENARIOS.read_bytes()
    csv_path, json_path, meta = run_benchmark.run(
        SCENARIOS, tmp_path, answer_fn=fake_answer, settings=FAKE_SETTINGS
    )

    rows = read_rows(csv_path)
    assert len(rows) == len(scenario_rows())
    assert [r["id"] for r in rows] == [r["id"] for r in scenario_rows()]
    assert list(rows[0].keys()) == list(read_rows(SCENARIOS)[0].keys())
    assert all(r["bot_answer"] for r in rows)
    assert all(r["refused"] == "false" for r in rows)
    for col in ("correct", "faithful", "hallucination", "refusal_ok"):
        assert all(r[col] == "" for r in rows)
    output_bytes = csv_path.read_bytes()
    crlf_count = output_bytes.count(b"\r\n")
    assert crlf_count in (0, output_bytes.count(b"\n"))
    assert output_bytes.count(b"\r") == crlf_count

    saved_meta = json.loads(json_path.read_text(encoding="utf-8"))
    for key in ("kb_version", "top_k", "relevance_threshold", "llm_model", "git_commit"):
        assert key in saved_meta
    assert saved_meta["scenarios_count"] == len(rows)
    assert saved_meta["errors_count"] == 0
    assert len(saved_meta["questions"]) == len(rows)
    assert SCENARIOS.read_bytes() == before

def test_run_benchmark_does_not_overwrite(tmp_path):
    first_csv, _, _ = run_benchmark.run(
        SCENARIOS, tmp_path, answer_fn=fake_answer, settings=FAKE_SETTINGS
    )
    first_bytes = first_csv.read_bytes()
    second_csv, _, _ = run_benchmark.run(
        SCENARIOS, tmp_path, answer_fn=fake_answer, settings=FAKE_SETTINGS
    )
    assert second_csv.name.endswith("_2.csv")
    assert first_csv.read_bytes() == first_bytes

def test_run_benchmark_survives_answer_exception(tmp_path):
    def flaky(question: str):
        if "адрес" in question.lower():
            raise RuntimeError("тестовый сбой")
        return fake_answer(question)

    csv_path, json_path, meta = run_benchmark.run(
        SCENARIOS, tmp_path, answer_fn=flaky, settings=FAKE_SETTINGS
    )
    rows = read_rows(csv_path)
    assert len(rows) == len(scenario_rows())
    assert meta["errors_count"] >= 1
    failed = [q["id"] for q in meta["questions"] if q["error"]]
    by_id = {r["id"]: r for r in rows}
    for qid in failed:
        assert by_id[qid]["refused"] == ""  # сбой - не отказ

def test_run_benchmark_marks_returned_error_as_technical_failure(tmp_path):
    def error_result(question: str):
        result = fake_answer(question)
        if "адрес" in question.lower():
            # Реальный answer() возвращает error в словаре, а не выбрасывает исключение.
            result["error"] = "Ollama timeout"
            result["refused"] = False
        return result

    csv_path, json_path, meta = run_benchmark.run(
        SCENARIOS, tmp_path, answer_fn=error_result, settings=FAKE_SETTINGS
    )
    rows = read_rows(csv_path)
    failed_ids = {q["id"] for q in meta["questions"] if q["error"]}
    by_id = {row["id"]: row for row in rows}

    assert failed_ids
    assert meta["errors_count"] == len(failed_ids)
    for question_id in failed_ids:
        assert by_id[question_id]["refused"] == ""
    for question_id, row in by_id.items():
        if question_id not in failed_ids:
            assert row["refused"] == "false"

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


def test_calc_metrics_on_fake_results(tmp_path, capsys):
    csv_path, _, _ = run_benchmark.run(
        SCENARIOS, tmp_path, answer_fn=fake_answer, settings=FAKE_SETTINGS
    )
    code = calc_metrics.main([str(csv_path)])
    out = capsys.readouterr().out
    assert code == 0, out
    scenarios = scenario_rows()
    n_retrieval = sum(
        1 for r in scenarios
        if r["in_kb"].strip().lower() == "yes" and r["expected_chunk_ids"].strip()
    )
    n_yes = sum(1 for r in scenarios if r["in_kb"].strip().lower() == "yes")
    n_no = sum(1 for r in scenarios if r["in_kb"].strip().lower() == "no")
    assert f"строк: {len(scenarios)}" in out
    assert f"HitRate@5: 0.0000 (0/{n_retrieval})" in out
    assert "MRR@5:" in out
    assert f"отказы по флагу (in_kb=no, refused=true): 0.0000 (0/{n_no})" in out
    assert f"отказы по флагу (in_kb=yes, refused=true): 0.0000 (0/{n_yes})" in out
    assert "n/a" in out

def test_calc_metrics_formulas(tmp_path, capsys):
    path = make_fake_results(tmp_path)
    assert calc_metrics.main([str(path)]) == 0
    out = capsys.readouterr().out
    # t1 hit на 1 месте (1), t2 на 3 месте (1/3), t3 hit на 2 месте (1) -> 3/3 и (1+1/3+1/2)/3
    assert "HitRate@5: 1.0000 (3/3)" in out
    assert f"MRR@5:     {(1 + 1 / 3 + 0.5) / 3:.4f}" in out
    # по одному размеченному фрагменту, и каждый найден: Recall 1.0, Precision 1/5
    assert "Recall@5:    1.0000" in out
    assert "Precision@5: 0.2000" in out
    assert "отказы по флагу (in_kb=no, refused=true): 0.5000 (1/2)" in out
    assert "отказы по флагу (in_kb=yes, refused=true): 0.3333 (1/3)" in out
    assert "correct (in_kb=yes)                  : 0.3333 (1/3)" in out
    assert "hallucination (in_kb=no)             : 0.5000 (1/2)" in out
    # разбор ошибок: t2 - найден, но не использован; t3 - порог слишком жёсткий?
    assert "t2: найден, но не использован" in out
    assert "t3: порог слишком жёсткий?" in out


def test_refusal_error_cause_distinguishes_generation_from_threshold():
    row = {"expected_chunk_ids": "evidence", "retrieved_chunk_ids": "evidence", "refused": "true"}
    assert "ложный отказ модели" in calc_metrics.guess_error_cause(row, {"context_chunk_ids": ["evidence"]}, 5)
    assert "порог" in calc_metrics.guess_error_cause(row, {"context_chunk_ids": []}, 5)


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


def test_refusal_ok_excludes_ambiguous():
    rows = [
        {"id": "a1", "category": "ambiguous", "in_kb": "yes", "refusal_ok": "yes"},
        {"id": "a2", "category": "area_schedule", "in_kb": "yes", "refusal_ok": "yes"},
        {"id": "a3", "category": "ambiguous", "in_kb": "yes", "refusal_ok": "no"},
    ]
    assert calc_metrics.label_rate(rows, "refusal_ok", in_kb="yes") == (1, 1, 1)


def test_expected_chunk_ids_match_current_kb():
    chunks_path = ROOT / "data" / "processed" / "chunks.jsonl"
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    chunk_docs = {chunk["chunk_id"]: chunk["doc_id"] for chunk in chunks}

    datasets = [
        (SCENARIOS, "expected_chunk_ids", "expected_doc_id"),
        (ROOT / "benchmark" / "scenarios_100_draft_2026-12-13.csv", "expected_chunk_ids", "expected_doc_id"),
        (ROOT / "benchmark" / "independent_questions_v0.1.csv", "evidence_chunk_ids", None),
    ]
    for path, ids_column, doc_column in datasets:
        for row in read_rows(path):
            ids = [value.strip() for value in row.get(ids_column, "").split(";") if value.strip()]
            for chunk_id in ids:
                assert chunk_id in chunk_docs, f"{path.name}:{row.get('id')} -> неизвестный chunk_id {chunk_id}"
            if doc_column and ids and row.get(doc_column):
                referenced_docs = {chunk_docs[chunk_id] for chunk_id in ids}
                assert row[doc_column] in referenced_docs, (
                    f"{path.name}:{row.get('id')} -> expected_doc_id не совпадает с expected_chunk_ids"
                )


def test_calc_metrics_by_category(tmp_path, capsys):
    """Разбивка HitRate@5 и MRR@5 по категориям совпадает с ручным подсчётом."""
    fieldnames = list(read_rows(SCENARIOS)[0].keys())
    rows = [
        # paraphrase: попадание на 1 месте (1) и на 2 месте (1/2) -> 2/2, (1 + 1/2) / 2 = 0.75
        dict(id="c1", category="paraphrase", in_kb="yes", expected_chunk_ids="a-01",
             retrieved_chunk_ids="a-01;b-01;c-01", bot_answer="ответ", refused="false"),
        dict(id="c2", category="paraphrase", in_kb="yes", expected_chunk_ids="b-01",
             retrieved_chunk_ids="a-01;b-01;c-01", bot_answer="ответ", refused="false"),
        # area_schedule: на 3 месте (1/3) и промах (0) -> 1/2, (1/3 + 0) / 2
        dict(id="c3", category="area_schedule", in_kb="yes", expected_chunk_ids="c-01",
             retrieved_chunk_ids="a-01;b-01;c-01", bot_answer="ответ", refused="false"),
        dict(id="c4", category="area_schedule", in_kb="yes", expected_chunk_ids="z-01",
             retrieved_chunk_ids="a-01;b-01;c-01", bot_answer="ответ", refused="false"),
        # in_kb=no не входит в выборку поиска, категория not_in_kb не печатается
        dict(id="c5", category="not_in_kb", in_kb="no", expected_chunk_ids="",
             retrieved_chunk_ids="a-01", bot_answer="нет данных", refused="true"),
    ]
    path = tmp_path / "results_test_categories.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    assert calc_metrics.main([str(path), "--k", "5"]) == 0
    out = capsys.readouterr().out
    assert "Поиск по категориям" in out
    by_cat = out.split("Поиск по категориям", 1)[1].split("Отказы по флагу", 1)[0]
    lines = {line.split()[0]: " ".join(line.split()) for line in by_cat.splitlines() if line.strip()}

    assert lines["paraphrase"] == "paraphrase HitRate@5: 1.0000 (2/2) MRR@5: 0.7500 (n=2)"
    schedule_mrr = (1 / 3 + 0) / 2
    assert lines["area_schedule"] == f"area_schedule HitRate@5: 0.5000 (1/2) MRR@5: {schedule_mrr:.4f} (n=2)"
    assert "not_in_kb" not in lines
    # общая метрика: 3 попадания из 4, MRR = (1 + 1/2 + 1/3 + 0) / 4
    assert "HitRate@5: 0.7500 (3/4)" in out
    assert f"MRR@5:     {(1 + 0.5 + 1 / 3 + 0) / 4:.4f}" in out


def test_review_and_final_gate(tmp_path, capsys):
    from scripts import review
    from scripts.result_pair import check_final, verify_pair

    def answer(q):
        return dict(fake_answer(q), answer="<script>alert(1)</script>", context_chunk_ids=["camp-0002-01"])

    path, meta_path, meta = run_benchmark.run(SCENARIOS, tmp_path, answer_fn=answer, settings=FAKE_SETTINGS)
    html = review.render(path, ROOT / "data/processed/chunks.jsonl")
    assert "&lt;script&gt;" in html and "<script>" not in html and "Контекст модели" in html
    assert calc_metrics.main([str(path), "--final"]) == 1
    assert "разметку" in capsys.readouterr().err
    rows = read_rows(path)
    for r in rows:
        r.update(correct="yes", faithful="yes", hallucination="no",
                 refusal_ok="yes" if r["in_kb"] == "yes" else "no")
        if r["category"] == "ambiguous":
            r["refusal_ok"] = ""
    check_final(rows, meta)
    rows[0]["hallucination"] = "yes"
    with pytest.raises(ValueError, match="q001"):
        check_final(rows, meta)
    rows[0]["bot_answer"] = "другой прогон"
    with pytest.raises(ValueError, match="CSV"):
        verify_pair(rows, meta)
    meta_path.unlink()
    assert calc_metrics.main([str(path), "--final"]) == 1


def test_new_run_clears_previous_qa_and_prints_latency(tmp_path, capsys):
    path = tmp_path / "input.csv"
    path.write_text("id,question,in_kb,expected_chunk_ids,retrieved_chunk_ids,bot_answer,refused,correct\n"
                    "x,Q,yes,z,,,,yes\n", encoding="utf-8")
    result, _, _ = run_benchmark.run(path, tmp_path, answer_fn=lambda q: dict(fake_answer(q), latency_ms=1230),
                                     settings=FAKE_SETTINGS)
    assert read_rows(result)[0]["correct"] == ""
    assert calc_metrics.main([str(result)]) == 0
    assert "p95 1.23" in capsys.readouterr().out


def test_exchange_and_extra_questions(tmp_path):
    from collections import Counter
    from scripts.export_exchange import export
    export(tmp_path)
    with (tmp_path / "questions_v0.2.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 100 and set(rows[0]) == {"id", "question", "kb_version"}
    extra = read_rows(ROOT / "benchmark/coverage_extra_v0.2.csv")
    previous = scenario_rows() + read_rows(ROOT / "benchmark/independent_questions_v0.2.csv")
    questions = {r["question"].casefold() for r in extra}
    assert len(extra) == len(questions) == 50 and len({r["id"] for r in extra}) == 50
    assert questions.isdisjoint(r["question"].casefold() for r in previous)
    assert list(Counter(r["area"] for r in extra).values()) == [5] * 10
    chunks = [json.loads(line) for line in (ROOT / "data/processed/chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    areas = {c["chunk_id"]: c["area"] for c in chunks}
    assert all(areas[r["candidate_chunk_id"]] == r["area"] for r in extra if r["candidate_chunk_id"])
