"""Сборка стресс-набора (~2000 вопросов) для проверки устойчивости бота.

Это НЕ замена основному benchmark (benchmark/scenarios.csv, 100 сценариев с эталонами,
которые команда проверяет по источникам). Стресс-набор нужен для массовой проверки поиска
и отказов на большом числе формулировок: сленг, опечатки, без знаков препинания,
вежливые и разговорные вступления, лишний контекст.

Откуда берутся вопросы:
1. Варианты всех сценариев основного benchmark. Разметка (in_kb,
   expected_chunk_ids, критерии) наследуется от исходного сценария.
2. benchmark/stress/seed_questions.tsv — вопросы, составленные по тексту фрагментов базы v0.2;
   ожидаемый фрагмент — тот, по которому составлен вопрос (плюс фрагменты-дубли того же факта).
3. Вопросы о заведующих кафедрами — по шаблону из фрагментов staff-0004…staff-0011.
4. benchmark/stress/seed_refusals.tsv — вопросы, на которые в базе ответа нет, и вопросы не по теме.

Варианты строятся детерминированно (без случайности), поэтому повторный запуск даёт тот же файл.

Запуск из корня репозитория:

    python scripts/gen_stress_set.py
    python scripts/gen_stress_set.py --out benchmark/stress/stress_set.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STRESS_DIR = ROOT / "benchmark" / "stress"
SCENARIOS = ROOT / "benchmark" / "scenarios.csv"
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
SEED_Q = STRESS_DIR / "seed_questions.tsv"
SEED_R = STRESS_DIR / "seed_refusals.tsv"
DEFAULT_OUT = STRESS_DIR / "stress_set.csv"

COLUMNS = [
    "id", "question", "category", "in_kb", "reference_answer_or_criteria",
    "expected_doc_id", "expected_chunk_ids", "retrieved_chunk_ids", "bot_answer",
    "refused", "correct", "faithful", "hallucination", "refusal_ok", "notes",
]

# Варианты этих вопросов впервые добавлены после PR #23. Дописываем их в конец,
# чтобы не перенумеровать существующие стресс-вопросы.
APPENDED_SCENARIOS = {"q040", "q085", "q086", "q087", "q091"}

# Обратный словарь сленга: нормальное слово -> как пишут студенты.
# Формы берутся из data/slang.csv, чтобы проверять ровно то, что бот обязан понимать.
SLANG_REVERSE: list[tuple[str, str]] = [
    (r"повышенн\w* (?:государственн\w* )?(?:академическ\w* )?стипенди\w*", "повышку"),
    (r"академическ\w* отпуск\w*", "академ"),
    (r"академическ\w* задолженност\w*", "хвосты"),
    (r"студенческ\w* билет\w*", "студак"),
    (r"физическ\w* культур\w*", "физре"),
    (r"заведующ\w* кафедр\w*", "завкаф"),
    (r"платн\w* обучени\w*", "платке"),
    (r"преподавател\w*", "преподы"),
    (r"стипенди\w*", "стипуху"),
    (r"общежити\w*", "общагу"),
    (r"университет\w*", "универе"),
    (r"расписани\w*", "расп"),
    (r"задолженност\w*", "долги"),
    (r"экзамен\w*", "экзы"),
    (r"библиотек\w*", "библу"),
    (r"аудитори\w*", "ауд"),
    (r"первокурсник\w*", "перваки"),
    (r"документ\w*", "доки"),
    (r"заявлени\w*", "заяву"),
    (r"практик[аиеуой]\w*", "практос"),
    (r"бассейн\w*", "бассик"),
    (r"работает", "воркает"),
    (r"сколько", "скока"),
    (r"пожалуйста", "плз"),
    (r"что", "чо"),
]

FILLERS = [
    "Подскажите, пожалуйста, ",
    "Слушай, ",
    "Здравствуйте! ",
    "Добрый день. ",
    "Магни, ",
    "А ",
]
CONTEXTS = [
    "Я первокурсник и пока ничего не понимаю. ",
    "Учусь на втором курсе. ",
    "Вопрос от заочника. ",
    "Мне срочно нужно узнать. ",
]

SCENARIO_VARIANTS = ["lower", "typo", "slang", "filler", "context"]
SEED_VARIANTS = ["typo", "slang", "lower", "filler", "context"]


def _h(text: str) -> int:
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def v_lower(q: str) -> str:
    q = q.lower()
    q = re.sub(r"[?!.,«»\"“”:;()]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


def v_typo(q: str) -> str:
    """1–2 опечатки: переставить две соседние буквы внутри длинного слова."""
    words = q.split(" ")
    cand = [i for i, w in enumerate(words) if len(w) >= 6 and re.fullmatch(r"[А-Яа-яЁё]+[?!.,]?", w)]
    if not cand:
        return q
    seed = _h(q)
    picks = sorted({cand[seed % len(cand)], cand[(seed // 7) % len(cand)]})[: 1 + (seed % 2)]
    for i in picks:
        w = words[i]
        core = w.rstrip("?!.,")
        tail = w[len(core):]
        pos = 1 + (seed % max(1, len(core) - 3))
        core = core[:pos] + core[pos + 1] + core[pos] + core[pos + 2:]
        words[i] = core + tail
    return " ".join(words)


def v_slang(q: str) -> str:
    out = q
    for pattern, repl in SLANG_REVERSE:
        out = re.sub(rf"(?i)(?<![\w-]){pattern}(?![\w-])", repl, out)
    if out == q:
        return q
    out = out.rstrip("?").rstrip() + ("?" if q.endswith("?") else "")
    return out[0].lower() + out[1:]


def v_filler(q: str) -> str:
    prefix = FILLERS[_h(q) % len(FILLERS)]
    # после «Здравствуйте!» и «Добрый день.» — новое предложение, после запятой и «А» — продолжение
    continues = prefix.rstrip().endswith(",") or prefix == "А "
    first = q[0].lower() + q[1:] if continues and len(q) > 1 and not q[:2].isupper() else q
    return prefix + first


def v_context(q: str) -> str:
    return CONTEXTS[_h(q) % len(CONTEXTS)] + q


VARIANT_FN = {"lower": v_lower, "typo": v_typo, "slang": v_slang, "filler": v_filler, "context": v_context}


def variants(q: str, kinds: list[str]) -> list[tuple[str, str]]:
    seen = {q}
    out: list[tuple[str, str]] = []
    for kind in kinds:
        text = VARIANT_FN[kind](q)
        if text and text not in seen:
            seen.add(text)
            out.append((kind, text))
    return out


def read_tsv(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        left, _, question = line.partition("\t")
        if not question:
            raise ValueError(f"{path.name}: нет табуляции в строке: {line!r}")
        rows.append((left.strip(), question.strip()))
    return rows


def load_chunks() -> dict[str, dict]:
    return {c["chunk_id"]: c for c in (json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip())}


DEPT_RE = re.compile(r"^Кафедра (.+?) МГТУ: (?:и\.о\. )?заведующ\w+ кафедрой — ([^.]+)\.")


def department_seeds(chunks: dict[str, dict]) -> list[tuple[str, str]]:
    out = []
    for cid, c in chunks.items():
        if not re.match(r"staff-00(0[4-9]|1[01])-", cid):
            continue
        m = DEPT_RE.match(c["text"])
        if not m:
            continue
        dept = m.group(1)
        out.append((cid, f"Кто заведует кафедрой {dept}?"))
        out.append((cid, f"Где находится кафедра {dept}?"))
        if "Телефон" in c["text"]:
            out.append((cid, f"Какой телефон у кафедры {dept}?"))
    return out


def build(seed_variants_per_question: int = 2) -> list[dict[str, str]]:
    chunks = load_chunks()
    rows: list[dict[str, str]] = []

    def add(question, category, in_kb, criteria, chunk_ids, variant, source):
        ids = [c for c in chunk_ids if c]
        missing = [c for c in ids if c not in chunks]
        if missing:
            raise ValueError(f"нет фрагментов {missing} (вопрос {question!r})")
        rows.append({
            "question": question,
            "category": category,
            "in_kb": in_kb,
            "reference_answer_or_criteria": criteria,
            "expected_doc_id": chunks[ids[0]]["doc_id"] if ids else "",
            "expected_chunk_ids": ";".join(ids),
            "notes": f"stress; variant={variant}; from={source}",
        })

    # 1. варианты сценариев основного benchmark
    with SCENARIOS.open(encoding="utf-8-sig", newline="") as fh:
        scenarios = list(csv.DictReader(fh))

    def add_scenario(sc: dict[str, str]) -> None:
        ids = [x for x in (sc.get("expected_chunk_ids") or "").split(";") if x]
        for kind, text in variants(sc["question"], SCENARIO_VARIANTS):
            add(text, sc["category"], sc["in_kb"], sc["reference_answer_or_criteria"], ids, kind, sc["id"])

    for sc in scenarios:
        if sc["id"] not in APPENDED_SCENARIOS:
            add_scenario(sc)

    # 2–3. вопросы по фрагментам базы: исходный вопрос + N вариантов по кругу
    seeds = read_tsv(SEED_Q) + department_seeds(chunks)
    for n, (ids_cell, question) in enumerate(seeds):
        ids = [x for x in ids_cell.split(";") if x]
        area = chunks[ids[0]]["area"]
        criteria = f"Ответ по фрагменту {ids[0]} базы v0.2, с источником; без выдуманных фактов"
        add(question, f"area_{area}", "yes", criteria, ids, "orig", ids[0])
        kinds = SEED_VARIANTS[n % len(SEED_VARIANTS):] + SEED_VARIANTS[: n % len(SEED_VARIANTS)]
        for kind, text in variants(question, kinds)[:seed_variants_per_question]:
            add(text, f"area_{area}", "yes", criteria, ids, kind, ids[0])

    # 4. вопросы без ответа и не по теме: исходный + 2 варианта
    for n, (category, question) in enumerate(read_tsv(SEED_R)):
        if category not in {"not_in_kb", "off_topic", "insufficient_or_conflict"}:
            raise ValueError(f"{SEED_R.name}: неизвестная категория {category!r}")
        criteria = (
            "Отказ: вопрос не по теме ассистента" if category == "off_topic"
            else "Честное сообщение, что в базе v0.2 таких сведений нет; без выдуманных фактов"
        )
        add(question, category, "no", criteria, [], "orig", "seed")
        kinds = SEED_VARIANTS[n % len(SEED_VARIANTS):] + SEED_VARIANTS[: n % len(SEED_VARIANTS)]
        for kind, text in variants(question, kinds)[:2]:
            add(text, category, "no", criteria, [], kind, "seed")

    for sc in scenarios:
        if sc["id"] in APPENDED_SCENARIOS:
            add_scenario(sc)

    # без дублей формулировок
    unique, seen = [], set()
    for r in rows:
        key = r["question"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)
    for i, r in enumerate(unique, 1):
        r["id"] = f"st{i:04d}"
        for col in COLUMNS:
            r.setdefault(col, "")
    return unique


def write(rows: list[dict[str, str]], out: Path) -> None:
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(buf.getvalue(), encoding="utf-8", newline="")


def summary(rows: list[dict[str, str]]) -> str:
    from collections import Counter

    by_kb = Counter(r["in_kb"] for r in rows)
    by_var = Counter(r["notes"].split("variant=")[1].split(";")[0] for r in rows)
    by_cat = Counter(r["category"] for r in rows)
    lines = [f"Всего вопросов: {len(rows)} (in_kb=yes: {by_kb['yes']}, in_kb=no: {by_kb['no']})"]
    lines.append("По вариантам: " + ", ".join(f"{k}={v}" for k, v in by_var.most_common()))
    lines.append("По категориям: " + ", ".join(f"{k}={v}" for k, v in sorted(by_cat.items())))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Собрать стресс-набор вопросов для бота")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--seed-variants", type=int, default=2, help="сколько вариантов на каждый вопрос по фрагменту")
    args = p.parse_args(argv)
    try:
        rows = build(args.seed_variants)
    except (OSError, ValueError) as exc:
        print(f"Не удалось собрать набор: {exc}", file=sys.stderr)
        return 1
    write(rows, args.out)
    print(f"Записано: {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}")
    print(summary(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
