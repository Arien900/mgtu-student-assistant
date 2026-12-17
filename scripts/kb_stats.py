"""Статистика базы знаний для документации и защиты: документы, фрагменты, объём по темам.

    python scripts/kb_stats.py            # таблица Markdown
    python scripts/kb_stats.py --json     # то же в JSON
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AREAS = {
    "structure": "Структура университета",
    "staff": "Преподаватели и сотрудники",
    "campus": "Корпуса, навигация, общежития",
    "schedule": "Расписание",
    "study_process": "Учебный процесс",
    "documents": "Справки и документы",
    "stipendii": "Стипендии и поддержка",
    "practice_career": "Практика и карьера",
    "services": "Студенческие сервисы",
    "student_life": "Внеучебная жизнь",
}


def collect(root: Path = ROOT) -> dict:
    with (root / "data" / "sources.csv").open(encoding="utf-8-sig", newline="") as f:
        sources = list(csv.DictReader(f))
    area_of = {s["doc_id"]: s["area"] for s in sources}
    chunks = [json.loads(line) for line in (root / "data" / "processed" / "chunks.jsonl").open(encoding="utf-8")]
    per = defaultdict(lambda: {"docs": set(), "chunks": 0, "chars": 0, "words": 0})
    for c in chunks:
        a = per[area_of.get(c["doc_id"], "?")]
        a["docs"].add(c["doc_id"])
        a["chunks"] += 1
        a["chars"] += len(c["text"])
        a["words"] += len(c["text"].split())
    urls = {s["source_url"] for s in sources if s.get("source_url")}
    total = {
        "kb_version": chunks[0].get("kb_version") if chunks else "",
        "sources_rows": len(sources),
        "unique_urls": len(urls),
        "documents": len({c["doc_id"] for c in chunks}),
        "chunks": len(chunks),
        "chars": sum(len(c["text"]) for c in chunks),
        "words": sum(len(c["text"].split()) for c in chunks),
        "areas": len([k for k in per if k in AREAS]),
    }
    areas = {k: {"title": AREAS.get(k, k), "docs": len(v["docs"]), "chunks": v["chunks"],
                 "chars": v["chars"], "words": v["words"]} for k, v in per.items()}
    return {"total": total, "areas": areas}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    st = collect()
    if args.json:
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0
    t = st["total"]
    print(f"База {t['kb_version']}: {t['documents']} документов, {t['chunks']} фрагментов, "
          f"{t['chars']} символов ({t['words']} слов), {t['areas']} тем, {t['unique_urls']} уникальных URL источников.\n")
    print("| Тема | Документов | Фрагментов | Символов | Слов |")
    print("|---|---:|---:|---:|---:|")
    for key in list(AREAS) + sorted(k for k in st["areas"] if k not in AREAS):
        a = st["areas"].get(key)
        if a:
            print(f"| {a['title']} | {a['docs']} | {a['chunks']} | {a['chars']} | {a['words']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
