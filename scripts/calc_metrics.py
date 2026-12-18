"""Подсчёт метрик по результатам прогона benchmark/results_<версия>_<дата>.csv.

Метрики и знаменатели - по docs/evaluation_method.md (§4 и §9):
- HitRate@k и MRR@k (и дополнительно Recall@k, Precision@k): сценарии с in_kb=yes и непустым expected_chunk_ids.
  Считаем по retrieved_chunk_ids (это top-k поиска, по §2 методики);
- correct: сценарии с in_kb=yes;
- faithful: сценарии с in_kb=yes, на которые бот ответил (refused=false);
- hallucination: отдельно in_kb=yes и in_kb=no;
- отказы: по флагу refused из прогона (правильные отказы на in_kb=no, ложные отказы
  на in_kb=yes) и по разметке refusal_ok (тоже отдельно in_kb=no и in_kb=yes).

Технические сбои (error в ответе answer(), записан в метаданных .json рядом с CSV)
показываем отдельно и не засчитываем как отказ.

Если колонка разметки пустая, печатаем n/a и сколько строк размечено.
Для каждого in_kb=yes с correct=no печатаем подсказку о причине ошибки (правило 3
первого прогона): фрагмент не найден / найден, но не использован / порог слишком
жёсткий / модель ошиблась. Это подсказка, окончательную причину ставит QA.

Запуск из корня репозитория:

    python scripts/calc_metrics.py benchmark/results_v0_2026-12-09.csv
    python scripts/calc_metrics.py benchmark/results_v0_2026-12-09.csv --k 5
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from statistics import median, mean
from math import ceil
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    raw = path.read_bytes().decode("utf-8-sig")
    return [dict(r) for r in csv.DictReader(io.StringIO(raw, newline=""))]


def split_ids(cell: str | None) -> list[str]:
    return [x.strip() for x in (cell or "").split(";") if x.strip()]


def norm(cell: str | None) -> str:
    return (cell or "").strip().lower()


def parse_bool(cell: str | None) -> bool | None:
    """true/false из колонки refused; пусто - неизвестно (например, сбой answer())."""
    value = norm(cell)
    if value in ("true", "yes", "1", "да"):
        return True
    if value in ("false", "no", "0", "нет"):
        return False
    return None


def load_meta(csv_path: Path, explicit: Path | None) -> tuple[dict[str, Any] | None, Path]:
    meta_path = explicit or csv_path.with_suffix(".json")
    if not meta_path.is_file():
        return None, meta_path
    try:
        return json.loads(meta_path.read_text(encoding="utf-8")), meta_path
    except (OSError, ValueError):
        return None, meta_path


def fmt_ratio(num: int, den: int, *, empty_is_na: bool = True) -> str:
    if den == 0 and empty_is_na:
        return f"n/a ({num}/{den})"
    if den == 0:
        return f"n/a ({num}/{den})"
    return f"{num / den:.4f} ({num}/{den})"


def retrieval_metrics(rows: list[dict[str, str]], k: int, failed_ids: set[str]) -> dict[str, Any]:
    hits = 0
    rr_sum = 0.0
    recall_sum = 0.0
    precision_sum = 0.0
    n = 0
    skipped_failed = 0
    not_run = 0
    for row in rows:
        if norm(row.get("in_kb")) != "yes":
            continue
        expected = set(split_ids(row.get("expected_chunk_ids")))
        if not expected:
            continue
        if row.get("id") in failed_ids:
            skipped_failed += 1
            continue
        if not row_was_run(row):
            not_run += 1
            continue
        retrieved = split_ids(row.get("retrieved_chunk_ids"))[:k]
        n += 1
        found = len(expected.intersection(retrieved))
        recall_sum += found / len(expected)
        precision_sum += found / k
        for rank, cid in enumerate(retrieved, start=1):
            if cid in expected:
                hits += 1
                rr_sum += 1.0 / rank
                break
    return {"hits": hits, "rr_sum": rr_sum, "n": n, "skipped_failed": skipped_failed, "not_run": not_run,
            "recall_sum": recall_sum, "precision_sum": precision_sum}


def label_rate(
    rows: list[dict[str, str]],
    field: str,
    *,
    in_kb: str,
    positive: str = "yes",
    require_answered: bool = False,
) -> tuple[int, int, int]:
    """Вернуть (числитель, знаменатель = размеченные строки выборки, всего строк в выборке)."""
    num = den = sample = 0
    for row in rows:
        if norm(row.get("in_kb")) != in_kb:
            continue
        # Для неоднозначных вопросов оцениваем корректность уточнения через correct,
        # но не включаем их в метрику правильных/ложных отказов.
        if field == "refusal_ok" and norm(row.get("category")) == "ambiguous":
            continue
        if (field == "refusal_ok" and norm(row.get("category")) == "insufficient_or_conflict"
                and parse_bool(row.get("refused")) is False and norm(row.get("notes")).startswith("conflict:")):
            continue
        if require_answered and parse_bool(row.get("refused")) is not False:
            continue
        sample += 1
        value = norm(row.get(field))
        if value not in ("yes", "no"):
            continue
        den += 1
        if value == positive:
            num += 1
    return num, den, sample


def row_was_run(row: dict[str, str]) -> bool:
    """Прогон заполняет bot_answer и refused, поэтому пустые обе колонки = строка не прогонялась."""
    return bool((row.get("bot_answer") or "").strip()) or parse_bool(row.get("refused")) is not None


def refusal_by_flag(rows: list[dict[str, str]], failed_ids: set[str]) -> dict[str, tuple[int, int, int]]:
    """Отказы по флагу refused: (refused=true, строки с известным refused, всего в выборке)."""
    out: dict[str, list[int]] = {"no": [0, 0, 0], "yes": [0, 0, 0]}
    for row in rows:
        in_kb = norm(row.get("in_kb"))
        if in_kb not in out:
            continue
        out[in_kb][2] += 1
        if row.get("id") in failed_ids:
            continue
        refused = parse_bool(row.get("refused"))
        if refused is None:
            continue
        out[in_kb][1] += 1
        if refused:
            out[in_kb][0] += 1
    return {k: tuple(v) for k, v in out.items()}  # type: ignore[misc]


def guess_error_cause(row: dict[str, str], meta_q: dict[str, Any] | None, k: int) -> str:
    """Подсказка причины для in_kb=yes, correct=no (правило 3 первого прогона)."""
    if meta_q and meta_q.get("error"):
        return f"технический сбой answer() ({meta_q['error']})"
    expected = set(split_ids(row.get("expected_chunk_ids")))
    retrieved = split_ids(row.get("retrieved_chunk_ids"))
    top = retrieved[:k]
    refused = parse_bool(row.get("refused"))
    found_pos = next((i for i, cid in enumerate(top, start=1) if cid in expected), None)

    if found_pos is None:
        deeper = next((i for i, cid in enumerate(retrieved, start=1) if cid in expected), None)
        if deeper is not None:
            return f"фрагмент не найден в top-{k} (есть в retrieved на месте {deeper})"
        return "фрагмент не найден"
    if refused is True:
        if meta_q and expected.intersection(meta_q.get("context_chunk_ids") or []):
            return f"ложный отказ модели (нужный фрагмент на месте {found_pos} и был в контексте)"
        return f"порог слишком жёсткий? (нужный фрагмент на месте {found_pos}, но бот отказал)"
    if meta_q is None:
        return f"нужный фрагмент найден (место {found_pos}); без метаданных .json не видно, ушёл ли он в LLM"
    context = set(meta_q.get("context_chunk_ids") or [])
    if not (expected & context):
        return f"найден, но не использован (нужный фрагмент на месте {found_pos}, в context_chunk_ids его нет)"
    return f"модель ошиблась (нужный фрагмент на месте {found_pos} и был в контексте)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Метрики по результатам прогона benchmark")
    parser.add_argument("results", type=Path, help="benchmark/results_<версия>_<дата>.csv")
    parser.add_argument("--meta", type=Path, default=None, help="файл метаданных .json (по умолчанию рядом с CSV)")
    parser.add_argument("--k", type=int, default=None, help="k для HitRate/MRR (по умолчанию TOP_K из метаданных, иначе 5)")
    parser.add_argument("--final", action="store_true", help="проверить полный прогон и разметку")
    args = parser.parse_args(argv)

    if not args.results.is_file():
        print(f"Нет файла: {args.results}", file=sys.stderr)
        return 1
    rows = read_csv(args.results)
    if not rows:
        print(f"В файле нет строк: {args.results}", file=sys.stderr)
        return 1
    for col in ("id", "in_kb", "expected_chunk_ids", "retrieved_chunk_ids", "refused"):
        if col not in rows[0]:
            print(f"В файле нет колонки {col}: {args.results}", file=sys.stderr)
            return 1

    meta, meta_path = load_meta(args.results, args.meta)
    if (meta_path.exists() or args.meta) and not isinstance(meta, dict):
        print("Повреждён JSON прогона", file=sys.stderr)
        return 1
    if meta and (not isinstance(meta.get("questions", []), list)
                 or not all(isinstance(q, dict) for q in meta.get("questions", []))):
        print("Некорректный список вопросов JSON", file=sys.stderr)
        return 1
    if meta and "results_sha256" in meta:
        if __name__ != "__main__" or __package__:
            from scripts.result_pair import verify_pair, check_final
        else:
            from result_pair import verify_pair, check_final
        try:
            if args.final:
                check_final(rows, meta)
            else:
                verify_pair(rows, meta)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
    else:
        if args.final:
            print("Для --final нужна исходная пара нового формата.", file=sys.stderr)
            return 1
        print("Предварительный расчёт. Связь CSV и JSON не подтверждена.")
    meta_by_id: dict[str, dict[str, Any]] = {}
    if meta:
        meta_by_id = {str(q.get("id")): q for q in meta.get("questions", [])}
    failed_ids = {qid for qid, q in meta_by_id.items() if q.get("error")}

    if args.k is not None:
        k = args.k
    elif meta and isinstance(meta.get("top_k"), int):
        k = meta["top_k"]
    else:
        k = 5

    if k < 1 or (meta and isinstance(meta.get("top_k"), int) and k > meta["top_k"]):
        print("k должно быть положительным и не больше TOP_K прогона", file=sys.stderr)
        return 1
    print(f"Файл результатов: {args.results}  строк: {len(rows)}")
    if meta:
        dirty = "  (есть незакоммиченные изменения)" if meta.get("git_dirty") else ""
        print(
            f"Прогон: kb_version={meta.get('kb_version')}  TOP_K={meta.get('top_k')}  "
            f"порог={meta.get('relevance_threshold')}  LLM={meta.get('llm_model')}  "
            f"эмбеддинги={meta.get('embedding_model')}  коммит={meta.get('git_commit') or 'нет git'}{dirty}  "
            f"дата={meta.get('run_started_at')}"
        )
    else:
        print(f"Метаданные прогона не найдены ({meta_path.name}): kb_version, TOP_K, порог, модель и коммит неизвестны")
    print(f"k = {k}")
    if meta and meta.get("hardware"):
        print("Конфигурация ПК", meta["hardware"])
    latencies = [q["latency_ms"] / 1000 for q in meta_by_id.values()
                 if not q.get("error") and isinstance(q.get("latency_ms"), (float, int))]
    if latencies:
        print(f"Время успешных ответов (n={len(latencies)}), с: медиана {median(latencies):.2f}, "
              f"среднее {mean(latencies):.2f}, p95 {sorted(latencies)[ceil(len(latencies) * .95) - 1]:.2f}, "
              f"максимум {max(latencies):.2f}")
    if failed_ids:
        print(f"Технические сбои answer() (в метрики не входят): {len(failed_ids)} - {', '.join(sorted(failed_ids))}")

    print()
    print("Поиск (выборка: in_kb=yes и непустой expected_chunk_ids):")
    rm = retrieval_metrics(rows, k, failed_ids)
    n = rm["n"]
    if n:
        print(f"  HitRate@{k}: {rm['hits'] / n:.4f} ({rm['hits']}/{n})")
        print(f"  MRR@{k}:     {rm['rr_sum'] / n:.4f} (сумма 1/rank = {rm['rr_sum']:.4f}, n={n})")
        # Дополнительно (метрики из задания): доля размеченных фрагментов в top-k и доля
        # размеченных среди k выданных (делим на k, даже если выдано меньше).
        print(f"  Recall@{k}:    {rm['recall_sum'] / n:.4f} (среднее по {n} сценариям)")
        print(f"  Precision@{k}: {rm['precision_sum'] / n:.4f} (среднее по {n} сценариям)")
    else:
        print(f"  HitRate@{k}: n/a (0/0)")
        print(f"  MRR@{k}:     n/a (0/0)")
    if rm["skipped_failed"]:
        print(f"  пропущено из-за сбоя answer(): {rm['skipped_failed']}")
    if rm["not_run"]:
        print(f"  не прогонялись (пустые bot_answer и refused): {rm['not_run']}")
    empty_retrieved = sum(
        1 for r in rows if norm(r.get("in_kb")) == "yes" and split_ids(r.get("expected_chunk_ids"))
        and not split_ids(r.get("retrieved_chunk_ids"))
    )
    if n and empty_retrieved == n:
        print("  retrieved_chunk_ids пустой у всех вопросов выборки: поиск ничего не вернул")

    print()
    print(f"Поиск по категориям (та же выборка: in_kb=yes и непустой expected_chunk_ids, по retrieved, k={k}):")
    if "category" not in rows[0]:
        print("  в файле нет колонки category, разбивка пропущена")
    else:
        by_cat: dict[str, list[dict[str, str]]] = {}
        for row in rows:
            by_cat.setdefault((row.get("category") or "").strip() or "(без категории)", []).append(row)
        width = max(len(c) for c in by_cat)
        shown = 0
        for cat in sorted(by_cat):
            crm = retrieval_metrics(by_cat[cat], k, failed_ids)
            if not crm["n"]:
                continue
            shown += 1
            cn = crm["n"]
            extra = ""
            if crm["skipped_failed"]:
                extra += f"  сбой answer(): {crm['skipped_failed']}"
            if crm["not_run"]:
                extra += f"  не прогонялись: {crm['not_run']}"
            print(
                f"  {cat:<{width}}  HitRate@{k}: {crm['hits'] / cn:.4f} ({crm['hits']}/{cn})"
                f"  MRR@{k}: {crm['rr_sum'] / cn:.4f} (n={cn}){extra}"
            )
        if not shown:
            print("  нет прогнанных сценариев выборки")

    print()
    print("Флаг refused показывает частоту отказов. Качество оценивает эксперт по refusal_ok.")
    rf = refusal_by_flag(rows, failed_ids)
    a, b, total = rf["no"]
    print(f"  отказы по флагу (in_kb=no, refused=true): {fmt_ratio(a, b)}  [всего in_kb=no: {total}]")
    a, b, total = rf["yes"]
    print(f"  отказы по флагу (in_kb=yes, refused=true): {fmt_ratio(a, b)}  [всего in_kb=yes: {total}]")

    print()
    print("Качество ответа по разметке QA (§9 методики):")

    qa_rows = [r for r in rows if r.get("id") not in failed_ids and row_was_run(r)]

    def show(title: str, res: tuple[int, int, int]) -> None:
        num, den, sample = res
        tail = f"  [размечено {den} из {sample}]" if den != sample else ""
        print(f"  {title}: {fmt_ratio(num, den)}{tail}")

    show("correct (in_kb=yes)                  ", label_rate(qa_rows, "correct", in_kb="yes"))
    show("faithful (in_kb=yes, refused=false)  ", label_rate(qa_rows, "faithful", in_kb="yes", require_answered=True))
    show("hallucination (in_kb=yes)            ", label_rate(qa_rows, "hallucination", in_kb="yes"))
    show("hallucination (in_kb=no)             ", label_rate(qa_rows, "hallucination", in_kb="no"))
    show("refusal_ok=yes (in_kb=no, прав. отказ)", label_rate(qa_rows, "refusal_ok", in_kb="no"))
    show("refusal_ok=yes (in_kb=yes)           ", label_rate(qa_rows, "refusal_ok", in_kb="yes"))
    show("refusal_ok=no  (in_kb=yes, ложн. отказ)", label_rate(qa_rows, "refusal_ok", in_kb="yes", positive="no"))

    print()
    print("Разбор ошибок: in_kb=yes и correct=no (сначала ошибки, потом числа):")
    bad = [r for r in qa_rows if norm(r.get("in_kb")) == "yes" and norm(r.get("correct")) == "no"]
    labeled_correct = sum(1 for r in qa_rows if norm(r.get("in_kb")) == "yes" and norm(r.get("correct")) in ("yes", "no"))
    if not labeled_correct:
        print("  разметка correct ещё не заполнена")
    elif not bad:
        print("  таких сценариев нет")
    else:
        for r in bad:
            cause = guess_error_cause(r, meta_by_id.get(r.get("id", "")), k)
            print(f"  {r.get('id')}: {cause}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
