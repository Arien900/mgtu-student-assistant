"""Скрипт прогона benchmark: вызываем answer() по всем сценариям и сохраняем результат.

Что делает (задача QA, Лера):
- читает benchmark/scenarios.csv и НЕ меняет его;
- для каждого сценария вызывает answer(question) из src/assistant.py;
- заполняет колонки прогона: retrieved_chunk_ids (в порядке rank, из поля retrieved),
  bot_answer, refused; колонки разметки (correct, faithful, hallucination, refusal_ok)
  очищает перед новым прогоном;
- сохраняет результат отдельным файлом benchmark/results_<kb_version>_<дата>.csv,
  существующий файл не перезаписывает: если имя занято, добавляет суффикс _2, _3, ...;
- рядом кладёт файл метаданных прогона с тем же именем и расширением .json:
  kb_version, TOP_K, порог релевантности, модель LLM, модель эмбеддингов, хэш коммита,
  а также полный ответ answer() по каждому сценарию (retrieved со score и rank,
  context_chunk_ids, error, latency_ms). CSV при этом остаётся ровно из 15 колонок,
  как описано в benchmark/README.md, поэтому метаданные вынесены в отдельный файл.

Ошибка answer() на одном вопросе не останавливает прогон: строка помечается сбоем
в метаданных, refused остаётся пустым (сбой - не отказ, см. docs/03_architecture.md,
контракт answer(), п. 2).

Запуск из корня репозитория:

    python scripts/run_benchmark.py
    python scripts/run_benchmark.py --scenarios benchmark/scenarios.csv --out-dir benchmark
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SMOKE_IDS = {"q003", "q025", "q030", "q038", "q040", "q083", "q085", "q086", "q087", "q089", "q091", "q100"}
RUN_COLUMNS = ("retrieved_chunk_ids", "bot_answer", "refused")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]], str]:
    """Прочитать CSV и запомнить, какие в нём переводы строк (в scenarios.csv - CRLF)."""
    raw = path.read_bytes().decode("utf-8-sig")
    lineterminator = "\r\n" if "\r\n" in raw else "\n"
    reader = csv.DictReader(io.StringIO(raw, newline=""))
    fieldnames = list(reader.fieldnames or [])
    rows = [dict(r) for r in reader]
    return fieldnames, rows, lineterminator


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]], lineterminator: str) -> None:
    """Записать CSV в UTF-8 (без BOM) с теми же переводами строк, что у исходника.

    Режим "x" - создать только новый файл: так результат прошлого прогона точно не затрём.
    """
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator=lineterminator, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    with path.open("x", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())


def git_info(root: Path) -> dict[str, Any]:
    """Хэш коммита и признак незакоммиченных изменений. Если git нет - None, без падения."""
    info: dict[str, Any] = {"git_commit": None, "git_dirty": None, "git_branch": None}
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=15
        )
        if commit.returncode == 0:
            info["git_commit"] = commit.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, timeout=15
        )
        if status.returncode == 0:
            # неотслеживаемые файлы результатов прошлых прогонов не считаем изменением кода
            changed = [
                line for line in status.stdout.splitlines()
                if not (line.startswith("??") and "benchmark/results_" in line.replace("\\", "/"))
            ]
            info["git_dirty"] = bool(changed)
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, capture_output=True, text=True, timeout=15
        )
        if branch.returncode == 0:
            info["git_branch"] = branch.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def choose_output_path(out_dir: Path, kb_version: str, date_str: str, *, stress_mode: str | None = None) -> Path:
    """Выбрать свободное имя, включая все сопутствующие файлы прогона."""
    safe_version = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in kb_version) or "unknown"
    prefix = f"results_stress_{stress_mode}" if stress_mode else "results"
    extensions = (".csv", ".json", ".md", ".partial.jsonl") if stress_mode else (".csv", ".json")
    stem = f"{prefix}_{safe_version}_{date_str}"
    candidate = out_dir / f"{stem}.csv"
    n = 2
    while any(candidate.with_suffix(ext).exists() for ext in extensions):
        candidate = out_dir / f"{stem}_{n}.csv"
        n += 1
    return candidate


def ordered_chunk_ids(retrieved: Any) -> list[str]:
    """chunk_id из retrieved в порядке rank (если rank нет - в порядке списка)."""
    items: list[tuple[int, int, str]] = []
    for pos, item in enumerate(retrieved or []):
        if isinstance(item, dict):
            cid = str(item.get("chunk_id") or "").strip()
            try:
                rank = int(item.get("rank"))
            except (TypeError, ValueError):
                rank = pos + 1
        else:
            cid = str(item).strip()
            rank = pos + 1
        if cid:
            items.append((rank, pos, cid))
    items.sort(key=lambda t: (t[0], t[1]))
    return [cid for _, _, cid in items]


def bool_to_cell(value: Any) -> str:
    return "" if value is None else str(value).strip().lower()


def question_meta(qid: str, result: dict) -> dict[str, Any]:
    """Общие поля JSON для основного и стресс-прогона."""
    return {
        "id": qid,
        "retrieved": result.get("retrieved") or [],
        "context_chunk_ids": result.get("context_chunk_ids") or [],
        "sources": result.get("sources") or [],
        "error": result.get("error"),
        "kb_version": result.get("kb_version"),
        "latency_ms": result.get("latency_ms"),
    }


def fill_result(row: dict, result: dict) -> None:
    """При техническом сбое поле отказа остаётся пустым."""
    row["retrieved_chunk_ids"] = ";".join(ordered_chunk_ids(result.get("retrieved")))
    row["bot_answer"] = str(result.get("answer") or "")
    row["refused"] = "" if result.get("error") else bool_to_cell(result.get("refused"))


def call_answer(answer_fn, question: str) -> dict[str, Any]:
    """Вызвать answer() и поймать исключение, чтобы прогон не упал на одном вопросе."""
    try:
        result = answer_fn(question)
    except Exception as exc:  # noqa: BLE001 - любой сбой одного вопроса записываем и идём дальше
        return {"error": f"исключение answer(): {type(exc).__name__}: {exc}"}
    if not isinstance(result, dict):
        return {"error": f"answer() вернул не dict, а {type(result).__name__}"}
    return result


def run(scenarios_path: Path, out_dir: Path, answer_fn=None, settings=None, *, smoke=False, progress=False) -> tuple[Path, Path, dict[str, Any]]:
    use_real_models = answer_fn is None
    collect_times = nullcontext
    if use_real_models:
        from src.llm import collect_generation_times

        collect_times = collect_generation_times
    if answer_fn is None or settings is None:
        from src.assistant import answer as default_answer
        from src.config import settings as default_settings

        answer_fn = answer_fn or default_answer
        settings = settings or default_settings

    started_at = datetime.now().astimezone()
    from scripts.check_models import hardware_info
    snapshot = git_info(ROOT)
    snapshot["hardware"] = hardware_info()
    chunks_file = ROOT / "data" / "processed" / "chunks.jsonl"
    kb_bytes = chunks_file.read_bytes()
    kb_hash = hashlib.sha256(kb_bytes).hexdigest()
    if use_real_models and {json.loads(line).get("kb_version") for line in kb_bytes.splitlines() if line.strip()} != {settings.kb_version}:
        raise ValueError("KB_VERSION в .env не соответствует базе знаний")
    scenarios_hash_before = hashlib.sha256(scenarios_path.read_bytes()).hexdigest()
    fieldnames, rows, lineterminator = read_csv(scenarios_path)
    missing = [c for c in ("id", "question", *RUN_COLUMNS) if c not in fieldnames]
    if missing:
        raise ValueError(f"В {scenarios_path} нет колонок: {', '.join(missing)}")

    if not rows or len({r.get("id") for r in rows if r.get("id")}) != len(rows):
        raise ValueError("Нужен непустой набор с уникальными идентификаторами")
    if smoke:
        rows = [r for r in rows if r["id"] in SMOKE_IDS]
        if len(rows) != len(SMOKE_IDS) or {r["id"] for r in rows} != SMOKE_IDS:
            raise ValueError("Для --smoke нужен основной набор из benchmark/scenarios.csv")
        out_dir = out_dir / "smoke"

    per_question: list[dict[str, Any]] = []
    kb_versions_from_answer: set[str] = set()
    errors = 0

    for n, row in enumerate(rows, 1):
        if progress:
            print(f"[{n}/{len(rows)}] {row['id']}  {row['question']}", flush=True)
        for key in ("correct", "faithful", "hallucination", "refusal_ok"):
            if key in row:
                row[key] = ""
        with collect_times() as generation_times:
            result = call_answer(answer_fn, row.get("question", ""))
        error = result.get("error")
        if error:
            errors += 1

        fill_result(row, result)
        item = question_meta(row["id"], result)
        item["generation_ms"] = round(sum(generation_times) / 1_000_000, 2) if generation_times else None
        per_question.append(item)
        if progress:
            print(f"  {result.get('latency_ms')} мс, отказ={row['refused']}, ошибка={error or '-'}", flush=True)
            if smoke:
                print(row["bot_answer"])
                print("Источники", [s.get("chunk_id") for s in result.get("sources", [])])
                print("Критерий", row.get("reference_answer_or_criteria", ""), flush=True)
        if result.get("kb_version"):
            kb_versions_from_answer.add(str(result["kb_version"]))

    now = datetime.now().astimezone()
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = choose_output_path(out_dir, settings.kb_version, now.strftime("%Y-%m-%d"))
    json_path = csv_path.with_suffix(".json")

    meta: dict[str, Any] = {
        "results_file": csv_path.name,
        "scenarios_file": str(scenarios_path.relative_to(ROOT)) if scenarios_path.is_relative_to(ROOT) else str(scenarios_path),
        "scenarios_sha256": scenarios_hash_before,
        "run_started_at": started_at.isoformat(timespec="seconds"),
        "run_finished_at": now.isoformat(timespec="seconds"),
        "smoke": smoke,
        "kb_sha256": kb_hash,
        "kb_unchanged": hashlib.sha256(chunks_file.read_bytes()).hexdigest() == kb_hash,
        "query_rewrite_below": getattr(settings, "query_rewrite_below", None),
        "max_chunks_per_doc": getattr(settings, "max_chunks_per_doc", None),
        "llm_timeout_s": getattr(settings, "llm_timeout_s", None),
        "llm_num_ctx": getattr(settings, "llm_num_ctx", None),
        "llm_num_threads": getattr(settings, "llm_num_threads", None),
        "kb_version": settings.kb_version,
        "kb_version_from_answer": sorted(kb_versions_from_answer),
        "top_k": settings.top_k,
        "relevance_threshold": settings.relevance_threshold,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        **snapshot,
        "scenarios_count": len(rows),
        "errors_count": errors,
        "questions": per_question,
    }

    from scripts.result_pair import fingerprint
    meta["results_sha256"] = fingerprint(rows)
    write_csv(csv_path, fieldnames, rows, lineterminator)
    scenarios_hash_after = hashlib.sha256(scenarios_path.read_bytes()).hexdigest()
    meta["scenarios_unchanged"] = scenarios_hash_before == scenarios_hash_after
    with json_path.open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    return csv_path, json_path, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Прогон benchmark: answer() по всем сценариям")
    parser.add_argument("--scenarios", type=Path, default=ROOT / "benchmark" / "scenarios.csv",
                        help="файл сценариев (только чтение)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmark",
                        help="куда сохранить results_<версия>_<дата>.csv и .json")
    parser.add_argument("--smoke", action="store_true", help="12 контрольных вопросов с выводом ответов и критериев")
    args = parser.parse_args(argv)

    if not args.scenarios.is_file():
        print(f"Нет файла сценариев: {args.scenarios}", file=sys.stderr)
        return 1

    try:
        csv_path, json_path, meta = run(args.scenarios.resolve(), args.out_dir.resolve(),
                                             smoke=args.smoke, progress=True)
    except (OSError, ValueError) as exc:
        print(f"Прогон не выполнен: {exc}", file=sys.stderr)
        return 1

    def rel(p: Path) -> str:
        return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)

    print(f"Сценариев в прогоне: {meta['scenarios_count']}")
    print(f"Результаты:  {rel(csv_path)}")
    print(f"Метаданные:  {rel(json_path)}")
    print(
        f"kb_version={meta['kb_version']}  TOP_K={meta['top_k']}  "
        f"порог={meta['relevance_threshold']}  LLM={meta['llm_model']}  "
        f"эмбеддинги={meta['embedding_model']}  коммит={meta['git_commit'] or 'нет git'}"
        + ("  (есть незакоммиченные изменения)" if meta.get("git_dirty") else "")
    )
    if meta["kb_version_from_answer"] and meta["kb_version_from_answer"] != [meta["kb_version"]]:
        print(f"ВНИМАНИЕ: answer() вернул другую kb_version: {meta['kb_version_from_answer']}")
    print(f"Сбоев answer(): {meta['errors_count']}")
    print("Файл сценариев не изменён" if meta["scenarios_unchanged"] else "ВНИМАНИЕ: файл сценариев изменился!")
    empty_retrieved = sum(1 for q in meta["questions"] if not q["retrieved"])
    if empty_retrieved == meta["scenarios_count"] and meta["scenarios_count"]:
        print("Поиск не вернул фрагменты. Проверьте ошибки в JSON, Ollama и индекс.")
    if not meta["kb_unchanged"]:
        print("ВНИМАНИЕ: база изменилась во время прогона!")
    if (meta["errors_count"] or not meta["kb_unchanged"] or not meta["scenarios_unchanged"]
            or meta["kb_version_from_answer"] != [meta["kb_version"]]):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
