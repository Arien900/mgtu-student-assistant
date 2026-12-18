"""Проверка соответствия результатов и метаданных после ручной разметки."""
import hashlib
import json

QA = {"correct", "faithful", "hallucination", "refusal_ok", "notes"}


def fingerprint(rows):
    # Excel может поменять переводы строк и порядок записей.
    data = [{k: (v or "").replace("\r\n", "\n") for k, v in row.items() if k not in QA}
            for row in sorted(rows, key=lambda r: r["id"])]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def verify_pair(rows, meta):
    if any(None in r or not r.get("id") for r in rows):
        raise ValueError("Повреждена строка CSV. Проверьте разделители и кавычки.")
    ids = {r["id"] for r in rows}
    questions = meta.get("questions")
    if (not isinstance(questions, list) or not all(isinstance(q, dict) for q in questions)
            or len(ids) != len(rows) or len(questions) != len(rows)
            or {q.get("id") for q in questions} != ids or meta.get("scenarios_count") != len(rows)
            or meta.get("results_sha256") != fingerprint(rows)):
        raise ValueError("CSV и JSON не совпадают. Возьмите исходную пару и изменяйте только разметку и notes.")


def check_final(rows, meta):
    """Финальный отчёт по основному набору v0.2 требует полной экспертной разметки."""
    verify_pair(rows, meta)
    if (meta.get("smoke") or not meta.get("kb_unchanged") or not meta.get("scenarios_unchanged")
            or meta.get("kb_version_from_answer") != [meta.get("kb_version")]
            or meta.get("errors_count") != 0 or any(q.get("error") for q in meta["questions"])
            or {r["id"] for r in rows} != {f"q{i:03}" for i in range(1, 101)}):
        raise ValueError("Для итогов нужен полный прогон q001–q100 без сбоев и смены базы или сценариев.")
    problems = []
    for row in rows:
        answered = row["refused"] == "false"
        known = row["in_kb"] == "yes"
        required = {"hallucination"}
        if known:
            required.add("correct")
            if answered:
                required.add("faithful")
        conflict = (row["category"] == "insufficient_or_conflict" and answered
                    and (row.get("notes") or "").lower().startswith("conflict:"))
        if conflict:
            required.update(("correct", "faithful"))
        elif row["category"] != "ambiguous":
            required.add("refusal_ok")
        labels = {k: (row.get(k) or "").lower().strip() for k in QA - {"notes"}}
        bad = [k for k, v in labels.items() if v not in {"yes", "no"} and (v or k in required)]
        if (conflict or row["category"] == "ambiguous") and labels["refusal_ok"]:
            bad.append("refusal_ok")
        if row["refused"] not in {"true", "false"} or not row["bot_answer"].strip():
            bad.append("ответ")
        if labels["faithful"] == labels["hallucination"] == "yes":
            bad.append("faithful/hallucination")
        if labels["refusal_ok"] == "yes" and (known != answered or (not known and labels["hallucination"] == "yes")):
            bad.append("refusal_ok")
        if known and not answered and labels["correct"] == "yes":
            bad.append("correct")
        if bad:
            problems.append(row["id"] + " " + ", ".join(sorted(set(bad))))
    if problems:
        raise ValueError("Проверьте разметку (" + str(len(problems)) + " строк)\n" + "\n".join(problems))
