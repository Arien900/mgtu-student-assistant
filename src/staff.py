"""Локальный поиск сотрудников по опубликованным ФИО без передачи запроса на сайт."""
from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "staff_directory.json"
_PERSON = re.compile(
    r"(?:(?:а )?кто (?:такой |такая |это )?|(?:преподаватель|препод|профессор|доцент) )?"
    r"([а-яё-]{2,}(?: [а-яё-]{2,}){0,2})", re.I,
)
_OFFICER = re.compile(
    r"(Ректор МГТУ им\. Г\.И\. Носова|Проректор (?:МГТУ )?по [а-яё ]+|Советник при ректорате)"
    r" — ([А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+)"
)


def _key(text: str) -> str:
    return text.casefold().replace("ё", "е")


@lru_cache(maxsize=1)
def records() -> list[dict]:
    entries = []
    for page in json.loads(DIRECTORY.read_text(encoding="utf-8")):
        for name, role in page["people"].items():
            department = page["title"].removeprefix("Состав кафедры ")
            text = f"{name} — {role}." if role else f"{name}."
            text += f" Кафедра {department}, МГТУ."
            digest = hashlib.sha256((page["url"] + text).encode()).hexdigest()[:16]
            entries.append(dict(chunk_id="directory-" + digest, title=page["title"],
                                source_url=page["url"], text=text, name=name))
    return entries


def lookup(question: str, chunks: list[dict]) -> tuple[str, list[dict]] | None:
    query = " ".join(question.strip(" ?!.").split())
    query = re.sub(r" в мгту$", "", query, flags=re.I)
    match = _PERSON.fullmatch(query)
    if not match:
        return None
    words = _key(match[1]).split()

    def matches(name: str) -> bool:
        parts = _key(name).split()
        return words == parts[:len(words)] or words == parts[1:2] + parts[:1]

    found = {}
    for chunk in chunks:
        if chunk.get("area") == "structure":
            for role, name in _OFFICER.findall(chunk["text"]):
                if matches(name):
                    found[_key(name)] = (name, f"{name} — {role[0].lower() + role[1:]}.", chunk)
    for entry in records():
        name = entry["name"]
        if matches(name):
            found.setdefault(_key(name), (name, entry["text"], entry))
    if not found:
        return None
    if len(found) > 1:
        names = sorted(item[0] for item in found.values())
        return "Напишите полное ФИО. В справочнике есть однофамильцы: " + ", ".join(names[:5]) + ".", []
    _, text, source = next(iter(found.values()))
    return text, [source]
