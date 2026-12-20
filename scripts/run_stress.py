"""Прогон стресс-набора (~2000 вопросов) с сохранением прогресса и сводкой.

Два режима:
- retrieval — только поиск (bge-m3) без генерации: HitRate@k/MRR@k по всем вопросам
  и «отказ по порогу» (лучший score ниже RELEVANCE_THRESHOLD). Быстро: минуты.
  Переписывания запроса моделью и проверки темы в этом режиме нет, поэтому отказов
  на вопросах не по теме здесь меньше, чем у настоящего бота.
- full — настоящий answer(), как в основном benchmark: поиск, порог, генерация, отказ.
  Медленно: на i7-12700KF порядка 3–6 с на вопрос, весь набор — несколько часов.

Прогресс пишется после каждого вопроса в <результат>.partial.jsonl. Если прогон прервался
(Ctrl+C, перезагрузка), повторите ту же команду с --resume — готовые вопросы не пересчитываются.

В конце рядом кладутся три файла (старые не перезаписываются):
- results_stress_<режим>_<версия>_<дата>.csv — 15 колонок, как у основного benchmark,
  его можно посчитать и scripts/calc_metrics.py;
- .json — метаданные прогона (версия базы, модели, коммит, retrieved со score, latency);
- .md — сводка по категориям и вариантам формулировок (её удобно переслать команде).

Запуск из корня репозитория:

    python scripts/run_stress.py --mode retrieval
    python scripts/run_stress.py --mode full
    python scripts/run_stress.py --mode full --resume
    python scripts/run_stress.py --mode full --sample 300     # быстрая проверка на части набора
"""
from __future__ import annotations

import argparse
import hashlib
import csv
import io
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_benchmark import (  # noqa: E402 - путь добавлен выше
    bool_to_cell,
    call_answer,
    git_info,
    ordered_chunk_ids,
    read_csv,
    write_csv,
)

DEFAULT_SET = ROOT / "benchmark" / "stress" / "stress_set.csv"
DEFAULT_OUT = ROOT / "benchmark" / "stress"


def variant_of(row: dict[str, str]) -> str:
    notes = row.get("notes") or ""
    return notes.split("variant=")[1].split(";")[0].strip() if "variant=" in notes else "—"


def pick_sample(rows: list[dict[str, str]], n: int) -> list[dict[str, str]]:
    """Равномерная детерминированная выборка: каждый (len/n)-й вопрос, все категории попадают."""
    if n <= 0 or n >= len(rows):
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


def retrieval_answer_fn(settings) -> Callable[[str], dict[str, Any]]:
    from src import retriever

    index = retriever.get_index(settings)

    def fn(question: str) -> dict[str, Any]:
        started = time.perf_counter()
        hits = index.search(question, settings.top_k, settings)
        best = hits[0].score if hits else 0.0
        return {
            "answer": "",
            "refused": best < settings.relevance_threshold,
            "sources": [],
            "retrieved": [h.as_retrieved() for h in hits],
            "context_chunk_ids": [],
            "error": None,
            "kb_version": settings.kb_version,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }

    return fn


def choose_path(out_dir: Path, mode: str, kb_version: str, date_str: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in kb_version) or "unknown"
    stem = f"results_stress_{mode}_{safe}_{date_str}"
    cand, n = out_dir / f"{stem}.csv", 2
    while any(cand.with_suffix(ext).exists() for ext in (".csv", ".json", ".md", ".partial.jsonl")):
        cand, n = out_dir / f"{stem}_{n}.csv", n + 1
    return cand


def latest_partial(out_dir: Path, mode: str) -> Path | None:
    parts = sorted(out_dir.glob(f"results_stress_{mode}_*.partial.jsonl"), key=lambda p: p.stat().st_mtime)
    return parts[-1] if parts else None


def fingerprint(set_path: Path, mode: str, settings, sample: int, limit: int) -> dict[str, Any]:
    """Связать контрольную точку с данными, кодом и настройками без токенов."""
    config = ("kb_version", "top_k", "max_chunks_per_doc", "relevance_threshold", "query_rewrite_below",
              "embedding_model", "llm_model", "llm_num_ctx", "llm_num_threads", "llm_timeout_s",
              "max_question_chars")
    files = [ROOT / "data/processed/chunks.jsonl", ROOT / "data/slang.csv", ROOT / "data/staff_directory.json",
             Path(getattr(settings, "messages_file", ROOT / "config/messages.yaml")),
             *sorted((ROOT / "src").glob("*.py")), Path(__file__)]
    return {
        "mode": mode, "sample": sample, "limit": limit,
        "set_sha256": hashlib.sha256(set_path.read_bytes()).hexdigest(),
        "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "settings": {key: getattr(settings, key, None) for key in config},
    }


def load_partial(path: Path, signature: dict[str, Any]) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    lines = path.read_bytes().splitlines()
    if not lines or json.loads(lines[0]).get("fingerprint") != signature:
        raise ValueError("Контрольная точка несовместима с этим прогоном. Запустите без --resume.")
    for i, line in enumerate(lines[1:], 1):
        try:
            item = json.loads(line)
        except ValueError:
            if i != len(lines) - 1:
                raise
            # При обрыве записи последнего ответа повторяем только этот вопрос.
            path.write_bytes(b"\n".join(lines[:i]) + b"\n")
            break
        done[item["id"]] = item
    return done


def fmt_eta(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    return f"{h} ч {rem // 60} мин" if h else f"{rem // 60} мин {rem % 60} с"


def summarize(rows: list[dict[str, str]], per_q: dict[str, dict[str, Any]], k: int) -> dict[str, Any]:
    """Сводка: поиск по in_kb=yes, отказы по флагу refused, по категориям и вариантам."""
    def bucket():
        return {"n": 0, "yes": 0, "hit": 0, "rr": 0.0, "no": 0, "refused_no": 0, "refused_yes": 0,
                "known_yes": 0, "known_no": 0, "errors": 0, "lat": []}

    groups: dict[str, dict[str, dict[str, Any]]] = {"всего": defaultdict(bucket), "категория": defaultdict(bucket),
                                                     "вариант": defaultdict(bucket)}
    misses: list[tuple[str, str, str]] = []
    for row in rows:
        q = per_q.get(row["id"])
        if q is None:
            continue
        keys = {"всего": "все вопросы", "категория": row.get("category", ""), "вариант": variant_of(row)}
        expected = [x for x in (row.get("expected_chunk_ids") or "").split(";") if x]
        got = ordered_chunk_ids(q.get("retrieved"))[:k]
        rank = next((i for i, cid in enumerate(got, 1) if cid in expected), None)
        refused = q.get("refused")
        for g, key in keys.items():
            b = groups[g][key]
            b["n"] += 1
            if q.get("error"):
                b["errors"] += 1
                continue
            if q.get("latency_ms") is not None:
                b["lat"].append(q["latency_ms"])
            if row.get("in_kb") == "yes":
                b["yes"] += 1
                if expected:
                    b["hit"] += 1 if rank else 0
                    b["rr"] += 1 / rank if rank else 0
                if refused is not None and not q.get("error"):
                    b["known_yes"] += 1
                    b["refused_yes"] += 1 if refused else 0
            elif row.get("in_kb") == "no":
                b["no"] += 1
                if refused is not None and not q.get("error"):
                    b["known_no"] += 1
                    b["refused_no"] += 1 if refused else 0
        if not q.get("error") and row.get("in_kb") == "yes" and expected and not rank:
            misses.append((row["id"], row["question"], ";".join(got[:3])))
    return {"groups": groups, "misses": misses}


def pct(a: int, b: int) -> str:
    return f"{a / b:.1%}" if b else "—"


def render_md(meta: dict[str, Any], summ: dict[str, Any], k: int) -> str:
    lines = [
        f"# Стресс-прогон: режим {meta['mode']}",
        "",
        f"- Файл набора: `{meta['set_file']}`, вопросов в прогоне: {meta['questions_count']}",
        f"- kb_version={meta['kb_version']}, TOP_K={meta['top_k']}, порог={meta['relevance_threshold']}, "
        f"LLM={meta['llm_model'] if meta['mode'] == 'full' else '— (только поиск)'}, эмбеддинги={meta['embedding_model']}",
        f"- Коммит: {meta.get('git_commit') or 'нет git'}{' (есть незакоммиченные изменения)' if meta.get('git_dirty') else ''}",
        f"- Начало: {meta['run_started_at']}, длительность: {fmt_eta(meta['duration_s'])}",
        "",
        f"HitRate@{k} и MRR@{k} считаются по вопросам с ответом в базе (in_kb=yes). "
        "«Правильные отказы» — доля отказов на вопросах без ответа (in_kb=no), "
        "«ложные отказы» — доля отказов на вопросах с ответом.",
        "",
    ]
    if meta["mode"] == "retrieval":
        lines += ["В режиме retrieval отказ — только по порогу score, без проверки темы и без генерации, "
                  "поэтому правильных отказов здесь меньше, чем у настоящего бота.", ""]
    for g in ("всего", "категория", "вариант"):
        lines += [f"## {'Итог' if g == 'всего' else 'По ' + ('категориям' if g == 'категория' else 'вариантам формулировок')}", "",
                  f"| {g} | вопросов | HitRate@{k} | MRR@{k} | правильные отказы | ложные отказы | сбои | среднее время, с |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for key, b in sorted(summ["groups"][g].items(), key=lambda kv: (-kv[1]["n"], kv[0])):
            mrr = f"{b['rr'] / b['yes']:.3f}" if b["yes"] else "—"
            lat = f"{sum(b['lat']) / len(b['lat']) / 1000:.1f}" if b["lat"] else "—"
            lines.append(
                f"| {key} | {b['n']} | {pct(b['hit'], b['yes'])} | {mrr} | "
                f"{pct(b['refused_no'], b['known_no'])} ({b['refused_no']}/{b['known_no']}) | "
                f"{pct(b['refused_yes'], b['known_yes'])} ({b['refused_yes']}/{b['known_yes']}) | {b['errors']} | {lat} |"
            )
        lines.append("")
    misses = summ["misses"]
    lines += [f"## Промахи поиска (нужный фрагмент не попал в top-{k}): {len(misses)}", ""]
    if misses:
        lines += ["| id | вопрос | что нашлось (top-3) |", "|---|---|---|"]
        lines += [f"| {i} | {q.replace('|', '/')} | {got} |" for i, q, got in misses[:150]]
        if len(misses) > 150:
            lines.append(f"| … | ещё {len(misses) - 150} в CSV | |")
    lines.append("")
    return "\n".join(lines)


def run(set_path: Path, out_dir: Path, mode: str, sample: int, limit: int, resume: bool,
        answer_fn=None, settings=None, quiet: bool = False) -> tuple[Path, dict[str, Any]]:
    if settings is None:
        from src.config import settings as default_settings
        settings = default_settings
    if sample < 0 or limit < 0:
        raise ValueError("Размер выборки не может быть отрицательным")
    signature = fingerprint(set_path, mode, settings, sample, limit)

    fieldnames, rows, lineterminator = read_csv(set_path)
    rows = pick_sample(rows, sample)
    if limit > 0:
        rows = rows[:limit]

    if not rows or len({r.get("id") for r in rows if r.get("id")}) != len(rows):
        raise ValueError("Нужен непустой набор с уникальными идентификаторами")

    out_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now().astimezone()
    partial = latest_partial(out_dir, mode) if resume else None
    if partial is not None:
        done = load_partial(partial, signature)
        csv_path = Path(str(partial).removesuffix(".partial.jsonl") + ".csv")
        if not quiet:
            print(f"Продолжаю прогон: {partial.name}, уже готово {len(done)}")
    else:
        done = {}
        csv_path = choose_path(out_dir, mode, settings.kb_version, started_at.strftime("%Y-%m-%d"))
        partial = Path(str(csv_path)[:-4] + ".partial.jsonl")

    if any(csv_path.with_suffix(ext).exists() for ext in (".csv", ".json", ".md")):
        raise ValueError("Результат уже существует. Запустите без --resume.")
    if answer_fn is None:
        if mode == "retrieval":
            answer_fn = retrieval_answer_fn(settings)
        else:
            from src.assistant import answer as answer_fn
    if not partial.exists():
        with partial.open("x", encoding="utf-8") as fh:
            fh.write(json.dumps({"fingerprint": signature}, ensure_ascii=False) + "\n")
    else:
        with partial.open("rb+") as fh:
            fh.seek(-1, 2)
            if fh.read(1) != b"\n":
                fh.write(b"\n")
    todo = [r for r in rows if r["id"] not in done]
    t0 = time.perf_counter()
    with partial.open("a", encoding="utf-8") as fh:
        try:
            for n, row in enumerate(todo, 1):
                result, exc_text = call_answer(answer_fn, row.get("question", ""))
                item = {
                    "id": row["id"],
                    "retrieved": result.get("retrieved") or [],
                    "answer": str(result.get("answer") or ""),
                    "refused": None if (exc_text or result.get("error")) else bool(result.get("refused")),
                    "context_chunk_ids": result.get("context_chunk_ids") or [],
                    "sources": result.get("sources") or [],
                    "error": exc_text or result.get("error"),
                    "kb_version": result.get("kb_version"),
                    "latency_ms": result.get("latency_ms"),
                }
                done[row["id"]] = item
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                fh.flush()
                if not quiet and (n % 10 == 0 or n == len(todo)):
                    elapsed = time.perf_counter() - t0
                    eta = elapsed / n * (len(todo) - n)
                    print(f"  {len(done)}/{len(rows)}  осталось ~{fmt_eta(eta)}", flush=True)
        except KeyboardInterrupt:
            print(f"\nОстановлено. Прогресс сохранён: {partial.name}. Продолжить: добавьте --resume", file=sys.stderr)
            raise

    for row in rows:
        item = done.get(row["id"], {})
        row["retrieved_chunk_ids"] = ";".join(ordered_chunk_ids(item.get("retrieved")))
        row["bot_answer"] = item.get("answer", "")
        row["refused"] = "" if item.get("error") else bool_to_cell(item.get("refused"))

    meta: dict[str, Any] = {
        "results_file": csv_path.name,
        "mode": mode,
        "fingerprint": signature,
        "resumed_count": len(rows) - len(todo),
        "set_file": str(set_path.relative_to(ROOT)) if set_path.is_relative_to(ROOT) else str(set_path),
        "run_started_at": started_at.isoformat(timespec="seconds"),
        "duration_s": round(time.perf_counter() - t0, 1),
        "kb_version": settings.kb_version,
        "top_k": settings.top_k,
        "relevance_threshold": settings.relevance_threshold,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        **git_info(ROOT),
        "questions_count": len(rows),
        "scenarios_count": len(rows),
        "errors_count": sum(1 for r in rows if done.get(r["id"], {}).get("error")),
        "questions": [{"id": r["id"], **{k: v for k, v in done.get(r["id"], {}).items() if k not in {"id", "answer"}}}
                      for r in rows],
    }
    if fingerprint(set_path, mode, settings, sample, limit) != signature:
        raise ValueError("Данные или код изменились во время прогона. Повторите без --resume.")
    write_csv(csv_path, fieldnames, rows, lineterminator)
    csv_path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    summ = summarize(rows, done, settings.top_k)
    csv_path.with_suffix(".md").write_text(render_md(meta, summ, settings.top_k), encoding="utf-8")
    partial.unlink(missing_ok=True)
    return csv_path, {"meta": meta, "summary": summ}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Прогон стресс-набора вопросов")
    p.add_argument("--set", type=Path, default=DEFAULT_SET, help="файл набора (по умолчанию benchmark/stress/stress_set.csv)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--mode", choices=["retrieval", "full"], default="retrieval")
    p.add_argument("--sample", type=int, default=0, help="взять N вопросов равномерно по набору")
    p.add_argument("--limit", type=int, default=0, help="взять первые N вопросов")
    p.add_argument("--resume", action="store_true", help="продолжить последний прерванный прогон этого режима")
    args = p.parse_args(argv)

    if not args.set.is_file():
        print(f"Нет файла набора: {args.set}. Соберите его: python scripts/gen_stress_set.py", file=sys.stderr)
        return 1
    try:
        csv_path, res = run(args.set.resolve(), args.out_dir.resolve(), args.mode, args.sample, args.limit, args.resume)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        print(f"Прогон не выполнен: {exc}", file=sys.stderr)
        return 1

    meta, summ = res["meta"], res["summary"]
    b = summ["groups"]["всего"]["все вопросы"]
    k = meta["top_k"]
    print()
    print(f"Вопросов: {meta['questions_count']}, сбоев: {meta['errors_count']}, время: {fmt_eta(meta['duration_s'])}")
    print(f"HitRate@{k}: {pct(b['hit'], b['yes'])}   MRR@{k}: {b['rr'] / b['yes']:.3f}" if b["yes"] else "")
    print(f"Правильные отказы (in_kb=no): {pct(b['refused_no'], b['known_no'])}   "
          f"ложные отказы (in_kb=yes): {pct(b['refused_yes'], b['known_yes'])}")
    rel = (lambda x: x.relative_to(ROOT) if x.is_relative_to(ROOT) else x)
    print(f"Сводка:     {rel(csv_path.with_suffix('.md'))}")
    print(f"Результаты: {rel(csv_path)}")
    return 2 if meta["errors_count"] else 0


if __name__ == "__main__":
    sys.exit(main())
