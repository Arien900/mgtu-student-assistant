"""Подготовить вопросы и критерии без ответов бота и внутренних заметок."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("id", "question", "category", "in_kb", "reference_answer_or_criteria",
          "expected_doc_id", "expected_chunk_ids")


def export(folder):
    with (ROOT / "benchmark/scenarios.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = (ROOT / "data/processed/chunks.jsonl").read_text(encoding="utf-8")
    version, = {json.loads(line)["kb_version"] for line in data.splitlines()}
    folder.mkdir(exist_ok=True, parents=True)
    for name, fields in [("questions", FIELDS[:2]), ("criteria", FIELDS)]:
        path = folder / f"{name}_{version}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*fields, "kb_version"])
            writer.writeheader()
            for row in rows:
                writer.writerow({**{k: row[k] for k in fields}, "kb_version": version})
        print(path)


if __name__ == "__main__":
    export(ROOT / "logs/exchange")
