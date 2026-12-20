"""Стресс-набор: генератор и скрипт прогона (без Ollama, ответ подменяется)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import gen_stress_set as gen  # noqa: E402
from scripts import run_stress  # noqa: E402

SET_FILE = ROOT / "benchmark" / "stress" / "stress_set.csv"


def _rows():
    with SET_FILE.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_committed_set_matches_generator():
    """Файл в репозитории собран текущим генератором (никто не правил его руками)."""
    built = gen.build()
    committed = _rows()
    assert [r["question"] for r in built] == [r["question"] for r in committed]
    assert [r["expected_chunk_ids"] for r in built] == [r["expected_chunk_ids"] for r in committed]


def test_set_is_large_unique_and_linked_to_kb():
    rows = _rows()
    chunks = gen.load_chunks()
    assert len(rows) >= 1900
    assert len({r["question"].strip().lower() for r in rows}) == len(rows)
    assert list(rows[0].keys()) == gen.COLUMNS
    for r in rows:
        ids = [x for x in r["expected_chunk_ids"].split(";") if x]
        if r["in_kb"] == "yes" and r["category"] != "ambiguous":
            assert ids, r["id"]
        if r["in_kb"] == "no":
            assert not ids, r["id"]
        assert all(i in chunks for i in ids), r["id"]
        assert r["expected_doc_id"] == (chunks[ids[0]]["doc_id"] if ids else "")
    with gen.SCENARIOS.open(encoding="utf-8-sig", newline="") as source:
        expected = {r["id"] for r in csv.DictReader(source)}
    assert expected <= {r["notes"].split("from=")[-1] for r in rows}
    assert gen.build() == rows


def test_variants_are_deterministic_and_change_text():
    q = "Сколько стоит проживание в общежитии?"
    assert gen.v_slang(q) == "скока стоит проживание в общагу?"
    assert gen.v_typo(q) == gen.v_typo(q) != q
    assert gen.v_lower(q) == "сколько стоит проживание в общежитии"
    assert gen.v_filler("Где пропуск?") in {p + "где пропуск?" for p in gen.FILLERS if p.rstrip().endswith(",") or p == "А "} | {
        p + "Где пропуск?" for p in gen.FILLERS
    }


def _fake_settings():
    return SimpleNamespace(kb_version="vtest", top_k=5, relevance_threshold=0.48,
                           llm_model="fake-llm", embedding_model="fake-emb")


def _write_set(path: Path, n: int = 6) -> list[dict[str, str]]:
    rows = []
    for i in range(1, n + 1):
        yes = i % 3 != 0
        rows.append({c: "" for c in gen.COLUMNS} | {
            "id": f"st{i:04d}", "question": f"вопрос {i}", "category": "area_x" if yes else "not_in_kb",
            "in_kb": "yes" if yes else "no", "expected_chunk_ids": "c1" if yes else "",
            "notes": f"stress; variant={'typo' if i % 2 else 'orig'}; from=seed",
        })
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=gen.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def _fake_answer(question: str) -> dict:
    n = int(question.split()[-1])
    if n == 5:
        raise RuntimeError("сбой")
    found = n % 3 != 0
    return {"answer": f"ответ {n}", "refused": not found, "sources": [], "context_chunk_ids": [],
            "retrieved": [{"chunk_id": "c9", "rank": 1, "score": 0.5}, {"chunk_id": "c1" if found else "c2", "rank": 2, "score": 0.4}],
            "error": None, "kb_version": "vtest", "latency_ms": 10}


def test_run_writes_csv_json_md(tmp_path):
    set_path = tmp_path / "set.csv"
    _write_set(set_path)
    csv_path, res = run_stress.run(set_path, tmp_path, "full", 0, 0, False,
                                   answer_fn=_fake_answer, settings=_fake_settings(), quiet=True)
    out = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [r["retrieved_chunk_ids"] for r in out][:2] == ["c9;c1", "c9;c1"]
    assert out[4]["refused"] == ""  # сбой — не отказ
    meta = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["errors_count"] == 1 and meta["questions_count"] == 6
    b = res["summary"]["groups"]["всего"]["все вопросы"]
    assert b["hit"] == 3 and abs(b["rr"] - 1.5) < 1e-9  # 4 «да»: три найдены на 2-м месте, один сбой
    assert b["refused_no"] == 2 and b["known_yes"] == 3  # 4 «да», один из них сбой
    md = csv_path.with_suffix(".md").read_text(encoding="utf-8")
    assert "HitRate@5" in md and "| typo |" in md
    assert not list(tmp_path.glob("*.partial.jsonl"))


def test_new_run_preserves_existing_reports_and_checkpoints(tmp_path):
    stem = "results_stress_full_vtest_2026-01-01"
    for suffix in (".partial.jsonl", "_2.md", "_3.json", "_4.csv"):
        (tmp_path / (stem + suffix)).touch()
    path = run_stress.choose_output_path(tmp_path, "vtest", "2026-01-01", stress_mode="full")
    assert path.name == stem + "_5.csv"


def test_resume_skips_done_questions(tmp_path):
    set_path = tmp_path / "set.csv"
    _write_set(set_path)
    calls: list[str] = []

    def stop_after_two(q):
        if len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(q)
        return _fake_answer(q)

    try:
        run_stress.run(set_path, tmp_path, "full", 0, 0, False, answer_fn=stop_after_two,
                       settings=_fake_settings(), quiet=True)
    except KeyboardInterrupt:
        pass
    assert len(list(tmp_path.glob("*.partial.jsonl"))) == 1

    rest: list[str] = []
    csv_path, _ = run_stress.run(set_path, tmp_path, "full", 0, 0, True,
                                 answer_fn=lambda q: rest.append(q) or _fake_answer(q),
                                 settings=_fake_settings(), quiet=True)
    assert rest == ["вопрос 3", "вопрос 4", "вопрос 5", "вопрос 6"]
    assert len(list(csv.DictReader(csv_path.open(encoding="utf-8")))) == 6


def test_sample_is_spread_over_set():
    rows = [{"id": str(i)} for i in range(100)]
    picked = run_stress.pick_sample(rows, 10)
    assert [r["id"] for r in picked] == [str(i) for i in range(0, 100, 10)]


def test_resume_rejects_changed_input_and_keeps_previous_progress(tmp_path):
    import pytest

    path = tmp_path / "set.csv"
    _write_set(path)
    cfg = _fake_settings()

    def stop(q):
        if q.endswith("2"):
            raise KeyboardInterrupt
        return _fake_answer(q)

    def run(resume):
        return run_stress.run(path, tmp_path, "full", 0, 0, resume,
                              answer_fn=stop, settings=cfg, quiet=True)

    with pytest.raises(KeyboardInterrupt):
        run(False)
    previous = next(tmp_path.glob("*.partial.jsonl"))
    saved = previous.read_bytes()
    cfg.top_k += 1
    with pytest.raises(ValueError, match="несовместима"):
        run(True)
    cfg.top_k -= 1
    path.write_text(path.read_text(encoding="utf-8").replace("вопрос 1", "вопрос 7"), encoding="utf-8")
    with pytest.raises(ValueError, match="несовместима"):
        run(True)
    with pytest.raises(KeyboardInterrupt):
        run(False)
    assert len(list(tmp_path.glob("*.partial.jsonl"))) == 2
    assert previous.read_bytes() == saved


def test_stress_error_is_not_a_retrieval_miss():
    rows = [{"id": "t", "in_kb": "yes", "expected_chunk_ids": "x", "category": "test"}]
    summary = run_stress.summarize(rows, {"t": {"error": "timeout", "latency_ms": 30000}}, 5)
    total = summary["groups"]["всего"]["все вопросы"]
    assert total["errors"] == 1 and total["yes"] == 0
    assert not total["lat"] and not summary["misses"]
