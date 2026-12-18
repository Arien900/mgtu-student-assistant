"""Сбор открытых ФИО и должностей из таблиц МГТУ. Сначала пишем кандидат в logs/."""
import html
import json
from pathlib import Path
import re
import time
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://magtu.ru"
LINK = re.compile(r'<a [^>]*href="(/sveden/struct/[^"]+)"[^>]*>\s*(Состав кафедры[^<]*)', re.I)
NAME = re.compile(r"\b[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)? [А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+(?:вич|вна|ична|ич)\b")
ROLE = re.compile(
    r"\bдолжность\s*:\s*(заведующ(?:ий|ая) кафедрой|старший преподаватель|преподаватель|"
    r"профессор|доцент|ассистент)\b", re.I,
)


def parse_people(document):
    body = document.partition('itemprop="articleBody"')[2]
    people = {}
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", body, re.S | re.I):
        text = " ".join(html.unescape(re.sub("<[^>]*>", " ", row)).split())
        name = NAME.search(text[:180])
        if not name or len(NAME.findall(text)) != 1:
            continue
        role = ROLE.search(text)
        people[name[0]] = role[1].lower() if role else ""
    return dict(sorted(people.items()))


def page(path, title, document):
    return {"title": title, "url": SITE + quote(path, safe="/%"), "people": parse_people(document)}


def main():
    pages = []
    with requests.Session() as session:
        response = session.get(SITE + "/sveden/employees.html", timeout=30)
        response.raise_for_status()
        links = dict(LINK.findall(response.content.decode("utf-8")))
        for path, title in links.items():
            time.sleep(1)
            path = html.unescape(path)
            response = session.get(SITE + path, timeout=30)
            response.raise_for_status()
            item = page(path, " ".join(html.unescape(title).split()), response.content.decode("utf-8"))
            print(item["title"], len(item["people"]))
            if item["people"]:
                pages.append(item)
    if not pages:
        raise ValueError("Списки не найдены, проверьте разметку сайта.")
    target = ROOT / "logs" / "staff_candidate.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Перед заменой data/staff_directory.json проверьте", target)


if __name__ == "__main__":
    main()
