#!/usr/bin/env python3
"""Проверка файла сценариев benchmark (путь к фрагментам по умолчанию берётся от корня репозитория).

  python scripts/validate_scenarios.py benchmark/scenarios.csv
  python scripts/validate_scenarios.py benchmark/scenarios_100_draft_2026-12-13.csv

Что проверяет: колонки, уникальность id, дубли и почти дубли вопросов, согласованность in_kb и expected_chunk_ids,
существование chunk_id в базе, непустой эталон, разбивку по категориям против плана из benchmark/README.md,
и подозрительные in_kb=no (вопрос слишком похож на текст фрагментов: проверить вручную).
Код возврата 1, если есть ошибки (предупреждения его не меняют).
"""
import argparse, csv, difflib, io, json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED = ["id", "question", "category", "in_kb", "reference_answer_or_criteria", "expected_doc_id", "expected_chunk_ids"]
PLAN = {"area": 40, "paraphrase": 15, "needs_chunk_search": 13, "ambiguous": 8, "not_in_kb": 10, "off_topic": 7, "insufficient_or_conflict": 7}
def norm(q):
    q = q.casefold().replace("ё", "е")
    q = re.sub(r"[^\w\s]", " ", q)
    return re.sub(r"\s+", " ", q).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", type=Path)
    ap.add_argument("--chunks", type=Path, default=ROOT / "data" / "processed" / "chunks.jsonl")
    ap.add_argument("--similar", type=float, default=0.85, help="порог похожести вопросов 0..1")
    a = ap.parse_args()
    raw = a.scenarios.read_bytes().decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(raw, newline="")))
    errors, warns = [], []
    if not rows:
        print("Файл пуст"); return 1
    miss = [c for c in REQUIRED if c not in rows[0]]
    if miss:
        print(f"ОШИБКА: нет колонок: {', '.join(miss)}")
        return 1
    chunks = {}
    if a.chunks.is_file():
        for l in a.chunks.read_text(encoding="utf-8").splitlines():
            if l.strip():
                c = json.loads(l); chunks[c["chunk_id"]] = c["text"]
    else:
        warns.append(f"нет файла фрагментов {a.chunks}: ссылки на chunk_id не проверены")
    ids = Counter(r["id"] for r in rows)
    errors += [f"повтор id: {i}" for i, n in ids.items() if n > 1]
    for r in rows:
        i = r["id"]
        if not r["reference_answer_or_criteria"].strip(): errors.append(f"{i}: пустой эталон")
        inkb = r["in_kb"].strip().lower()
        exp = [x for x in r["expected_chunk_ids"].split(";") if x.strip()]
        if inkb not in ("yes", "no"): errors.append(f"{i}: in_kb должно быть yes/no, а не {r['in_kb']!r}")
        if inkb == "yes" and not exp: errors.append(f"{i}: in_kb=yes, но нет expected_chunk_ids")
        if inkb == "no" and exp: errors.append(f"{i}: in_kb=no, но указаны expected_chunk_ids")
        if chunks:
            errors += [f"{i}: chunk_id {c} нет в базе" for c in exp if c not in chunks]
    # дубли и почти дубли
    qs = [(r["id"], norm(r["question"])) for r in rows]
    for x in range(len(qs)):
        for y in range(x + 1, len(qs)):
            s = difflib.SequenceMatcher(None, qs[x][1], qs[y][1]).ratio()
            if qs[x][1] == qs[y][1]: errors.append(f"{qs[x][0]} и {qs[y][0]}: одинаковые вопросы")
            elif s >= a.similar: warns.append(f"{qs[x][0]} и {qs[y][0]}: почти дубли (похожесть {s:.2f})")
    # категории
    cats = Counter("area" if r["category"].startswith("area_") else r["category"] for r in rows)
    print("Категории:", dict(cats), "| in_kb:", dict(Counter(r["in_kb"] for r in rows)))
    if len(rows) == 100:
        for k, v in PLAN.items():
            if cats.get(k, 0) != v: warns.append(f"категория {k}: {cats.get(k, 0)} вместо {v} по плану")
        extra = set(cats) - set(PLAN)
        if extra: warns.append(f"категории вне плана: {sorted(extra)}")
    # подозрительные in_kb=no: вопрос слишком похож на фрагмент
    if chunks:
        for r in rows:
            if r["in_kb"].strip().lower() != "no": continue
            words = {w[:6] for w in norm(r["question"]).split() if len(w) >= 5}
            for cid, text in chunks.items():
                t = norm(text); common = {w for w in words if w in t}
                if len(words) >= 3 and len(common) >= 3:
                    warns.append(f"{r['id']} (in_kb=no): много общих слов с {cid} ({', '.join(sorted(common))}), проверьте, что ответа в базе нет")
    print(f"Строк: {len(rows)}")
    for w in warns: print("ВНИМАНИЕ:", w)
    for e in errors: print("ОШИБКА:", e)
    print("Итог:", "есть ошибки" if errors else "ошибок нет", f"({len(errors)} ошибок, {len(warns)} предупреждений)")
    return 1 if errors else 0

if __name__ == "__main__":
    sys.exit(main())
