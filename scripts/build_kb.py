"""Сборка базы знаний в UTF-8 из реестра источников и локальных карточек."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/sources.csv"
OUTPUT = ROOT / "data/processed/chunks.jsonl"
KB_VERSION = "v0.1"


def build_chunks():
    chunks = []
    seen_sources = set()
    seen_texts = set()

    with SOURCES.open(encoding="utf-8-sig", newline="") as stream:
        for source in csv.DictReader(stream):
            doc_id = source["doc_id"]
            if doc_id in seen_sources:
                raise ValueError(f"Повторяющийся идентификатор документа: {doc_id}")
            seen_sources.add(doc_id)
            if source["status"] != "actual" or not source["local_path"]:
                continue

            card = (ROOT / source["local_path"]).read_text(encoding="utf-8")
            _, marker, body = card.partition("\n## Содержание\n")
            if not marker or not body.strip():
                raise ValueError(f"В карточке отсутствует содержание: {doc_id}")

            for number, paragraph in enumerate(body.strip().split("\n\n"), start=1):
                text = " ".join(paragraph.split())
                if not text:
                    continue
                normalized = text.casefold()
                if normalized in seen_texts:
                    raise ValueError(f"Повторяющийся текст фрагмента: {doc_id}-{number:02d}")
                seen_texts.add(normalized)
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}-{number:02d}",
                        "doc_id": doc_id,
                        "text": text,
                        "title": source["title"],
                        "source_url": source["source_url"],
                        "area": source["area"],
                        "accessed_date": source["accessed_date"],
                        "published_date": source["published_date"],
                        "updated_date": source["updated_date"],
                        "status": source["status"],
                        "kb_version": KB_VERSION,
                    }
                )
    return chunks


if __name__ == "__main__":
    chunks = build_chunks()
    payload = "".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks)
    OUTPUT.write_text(payload, encoding="utf-8", newline="\n")
    print(f"Число фрагментов: {len(chunks)}")
