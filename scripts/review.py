"""Локальная сверка эталонов и ответов с текстами фрагментов без вызова моделей."""
import argparse
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import sys

if __package__:
    from .result_pair import verify_pair
else:
    from result_pair import verify_pair

ROOT = Path(__file__).resolve().parents[1]


def render(source, kb):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = kb.read_bytes()
    chunks = {c["chunk_id"]: c for c in map(json.loads, data.splitlines())}
    questions = {}
    if source.resolve() != (ROOT / "benchmark/scenarios.csv").resolve():
        meta = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
        verify_pair(rows, meta)
        if not meta["kb_unchanged"] or hashlib.sha256(data).hexdigest() != meta["kb_sha256"]:
            raise ValueError("Нужен снимок базы, использованный при прогоне.")
        questions = {q["id"]: q for q in meta["questions"]}
        if any(key.startswith("directory-") for q in questions.values() for key in q["context_chunk_ids"]):
            if not __package__:
                sys.path.insert(0, str(ROOT))
            from src.staff import records
            chunks.update({entry["chunk_id"]: entry for entry in records()})

    def evidence(ids):
        result = []
        for key in ids:
            c = chunks[key]
            url = escape(c["source_url"])
            link = f'<a href="{url}" rel="noreferrer">{url}</a>' if url.startswith("https://") else url
            result.append(f'<p><b>{escape(key)}</b> · {escape(c["title"])}<br>{escape(c["text"])}<br>{link}</p>')
        return "".join(result) or "Нет фрагментов"

    parts = ['''<!doctype html><meta charset="utf-8"><html lang="ru"><title>Магни · Сверка</title>
<style>body{max-width:980px;margin:auto;padding:1rem;font:17px/1.5 system-ui;color:#172541;
overflow-wrap:anywhere}article{border-top:3px solid #19766b;margin-top:2rem}a{color:#075b9c}
blockquote{background:#edf6f5;padding:1rem;margin:0;white-space:pre-wrap}summary{cursor:pointer}</style>
<h1>Магни · Сверка по источникам</h1>
<p>Проверяйте критерии по первоисточнику. Для оценки обоснованности используйте только контекст модели.
Метки yes/no вносите в копию CSV. Поиск по номеру вопроса доступен через Ctrl+F.</p>''']
    for row in rows:
        key = row["id"]
        expected = [x.strip() for x in row["expected_chunk_ids"].split(";") if x.strip()]
        parts.append(f'<article><h2>{escape(key)} · {escape(row["question"])}</h2>'
                     f'<p>{escape(row["category"])} · in_kb={escape(row["in_kb"])}</p>'
                     f'<b>Критерий</b><p>{escape(row["reference_answer_or_criteria"])}</p>'
                     f'<details><summary>Эталонные фрагменты</summary>{evidence(expected)}</details>'
                     f'<p>{escape(row["notes"])}</p>')
        if questions:
            q = questions[key]
            cited = ", ".join(s["chunk_id"] for s in q["sources"])
            total = q.get("latency_ms")
            generation = q.get("generation_ms")
            timing = f'Время answer() · {total} мс' if total is not None else 'Время answer() не записано'
            if generation is not None:
                timing += f' · генерация токенов ответа Ollama · {generation} мс'
            parts.append(f'<blockquote>{escape(row["bot_answer"])}</blockquote>'
                         f'<p>{escape(timing)}</p>'
                         f'<p>Отказ по флагу · {escape(row["refused"])} · {escape(str(q["error"] or ""))}</p>'
                         f'<p>Поиск · {escape(row["retrieved_chunk_ids"])}<br>Источники из sources · {escape(cited)}</p>'
                         f'<details><summary>Контекст модели</summary>{evidence(q["context_chunk_ids"])}</details>')
        parts.append("</article>")
    return "\n".join(parts) + "</html>"


def save(source):
    folder = ROOT / "logs" / "review"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (source.stem + ".html")
    target.write_text(render(source, ROOT / "data/processed/chunks.jsonl"), encoding="utf-8")
    print("Сверка с источниками", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=ROOT / "benchmark/scenarios.csv")
    try:
        save(parser.parse_args().csv)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        sys.exit(f"Проверьте CSV, JSON и версию базы. {exc}")
