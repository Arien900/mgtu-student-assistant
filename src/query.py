"""Подготовка русскоязычных запросов без обращения к генеративной модели."""
from __future__ import annotations

import re
from collections import defaultdict

# Частые служебные слова и формы, которых может не быть в повествовательных текстах базы.
_COMMON = """
где когда какой какая какие сколько размер адрес телефон кабинет аудитория аудитории общежитий
приём приёма прийти принимают начинается заканчивается придёт придут получу
работает работаете закрывается открывается находится найти требуется можно подскажите подскажи
скажите расскажите узнать посмотреть именно составляет состоит занимается занимаются
сегодня сейчас завтра уточнения группы группе группой расписание преподавателей втором высшем
разделе разделах разделом личном личный номере получить подать нужна справка колледже общежитии
практика кафедра институт университет профсоюзе преподаватель студенты расписания
""".split()
_WORD = re.compile(r"(?<![\w@./-])[а-яёА-ЯЁ]{5,32}(?![\w@/-]|\.[a-zа-я])")
_INTRO = re.compile(
    r"^(?:(?:здравствуйте|привет|добро(?:е утро|го дня)|добрый (?:день|вечер)|магни|слушай(?:те)?)"
    r"\s*[,!.:]+\s*|(?:подскажи(?:те)?|скажи(?:те)?|расскажи(?:те)?)(?:,? пожалуйста)?(?:\s*[,!:]+\s*|\s+)"
    r"|(?:мне )?(?:очень |срочно )?(?:нужно|хочу) (?:узнать|уточнить)[.!:,]+\s*)+", re.I,
)
_BACKGROUND = re.compile(
    r"^(?:вопрос от [а-яё-]+|я (?:студент(?:ка)?|первокурсник|первокурсница|заочник|заочница)"
    r"(?: и (?:пока )?(?:ничего )?не (?:понимаю|знаю|разбираюсь))?|учусь на \w+ курсе)[.!:]\s+", re.I,
)


def subject(text: str) -> str:
    """Убираем представление только для поиска. Условия студента остаются в вопросе модели."""
    return _BACKGROUND.sub("", text) or text


def factual_subject(text: str) -> str:
    """Представление не меняет адрес, состав подразделения и другие справочные факты."""
    topic = subject(text)
    if topic != text and re.search(
        r"(?i)\b(?:телефон|адрес|сайт|кабинет|улице|кбк|находится|расположен\w*|"
        r"заведует|должность|существует|есть ли в|названы в|перечислены в|где дирекция|"
        r"с какого возраста|указан для)\b", topic
    ) and not re.search(r"(?i)\b(?:мне|мо[йяеи]|положен\w*|заявлен\w*|право|получить|подать)\b", topic):
        return topic
    return text


_ALIASES = {
    "скока": "сколько", "скоко": "сколько", "доки": "документы",
    "повышку": "повышенную стипендию", "академ": "академический отпуск",
    "библу": "библиотеку", "библа": "библиотека", "ауд": "аудитория",
}


def expand_short_forms(text: str) -> str:
    """Раскрываем целые слова, оставляя коды, URL и имена без замен."""
    text = re.sub(r"(?<![\w/.-])[а-яё]+(?![\w/-])", lambda m: _ALIASES.get(m[0], m[0]), text)
    return re.sub(r"(?i)\bсколько\s+общаг\w*\b(?!\s+стоит)", "сколько общежитий", text)


def _key(word: str) -> str:
    return word.casefold().replace("ё", "е")


def housing_eligibility(text: str) -> bool:
    q = _key(text)
    return bool(re.search(r"\b(?:общаг|общежити)", q)
                and re.search(r"\b(?:кому|право|положен\w*|дают ли|дадут ли|предостав\w+ ли)\b", q)
                and not re.search(r"\b(?:льгот|приоритет|очеред|бесплат|плат|цена|стоит|стоимость|скидк)", q))


def staff_listing(text: str) -> bool:
    q = _key(text)
    return bool(re.search(r"\bпрепод", q) and re.search(r"\b(?:филиал|колледж)", q)
                and re.search(r"\b(?:состав|списк\w*|переч\w*|посмотреть)\b", q)
                and not re.search(r"\b(?:консультац|занят|расписан|контакт)", q))


def _terms(text: str) -> set[str]:
    return {_key(w)[:7] for w in re.findall(r"[а-яёА-ЯЁ]{7,}", text)}


# Редкость глагола в справочнике сама по себе не указывает на тему вопроса.
_GENERIC = _terms(" ".join(_COMMON) + " смотреть подавать подают информацию относятся относится "
                  "отображаются названы указаны основном главного описание конкретный служебный "
                  "документы семестре утвержден регулируется назначенные заявлений проходят")


class Vocabulary:
    def __init__(self, chunks, slang):
        self.words = {_key(w) for w in [*_COMMON, *slang]}
        self.postings = defaultdict(set)
        self.families = defaultdict(set)
        self.details = []
        for i, chunk in enumerate(chunks):
            text = chunk["text"]
            self.details.append(_key(text))
            self.words.update(_key(w) for w in _WORD.findall(text) if w.islower())
            for term in _terms(text):
                self.postings[term].add(i)
            for word in re.findall(r"[а-яёА-ЯЁ]{6,}", text):
                self.families[_key(word)[:6]].add(i)

    def correct(self, match: re.Match) -> str:
        word = match[0]
        key = _key(word)
        if key in self.words or not (word.islower() or word.istitle()):
            return word
        candidates = set()
        for i in range(len(key) - 1):
            candidate = key[:i] + key[i:i+2][::-1] + key[i+2:]
            if candidate in self.words:
                candidates.add(candidate)
        if len(candidates) != 1:
            return word
        corrected = candidates.pop()
        return corrected.capitalize() if word.istitle() else corrected

    def clean(self, text: str) -> str:
        request = _INTRO.sub("", text).strip() or text
        return expand_short_forms(_WORD.sub(self.correct, request))

    def bonuses(self, query: str, scores: list[float]) -> dict[int, float]:
        """Редкие термины помогают отличить тему от семантически близких соседей."""
        bonus = {}
        if not scores:
            return bonus
        best = max(range(len(scores)), key=scores.__getitem__)
        # ФИО в документах встречается в обоих порядках.
        for name in re.findall(r"\b[А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+ [А-ЯЁ][а-яё-]+\b", query):
            a, b, c = _key(name).split()
            for i, text in enumerate(self.details):
                if scores[i] >= 0.35 and re.search(rf"\b(?:{a} {b} {c}|{b} {c} {a})\b", text):
                    bonus[i] = 0.14

        def represented(term: str) -> bool:
            return term[:6] in self.details[best]

        for term in _terms(query) - _GENERIC:
            ids = self.postings.get(term, ())
            if represented(term) or not ids or len(self.families[term[:6]]) > 4:
                continue
            for i in ids:
                if scores[i] >= 0.35:
                    bonus[i] = max(bonus.get(i, 0), 0.14 / len(ids)**0.5)
        # Термины с общим началом («представитель» и «представительство»)
        # различаем по длинной основе. Не складываем бонусы за одно слово.
        for word in re.findall(r"[а-я]{11,}", _key(query)):
            ids = self.postings.get(word[:7], ())
            exact = [i for i in ids if word[:-2] in self.details[i]]
            if word[:7] not in _GENERIC and not represented(word) and len(exact) == 1 and scores[exact[0]] >= 0.35:
                bonus[exact[0]] = 0.14
        # Для запросов о количестве и перечнях различаем общую сводку и
        # отдельные примеры. Используем только явно подписанные значения.
        q = _key(query)
        patterns = []
        # Явная метка строки таблицы важнее соседних примеров с другими кодами.
        for label in re.findall(r"(?<![\w-])\d+-(?!\w)", q):
            if "префикс" in q:
                patterns.append(rf"«{re.escape(label)}»\s*—")
        count = re.search(r"\bсколько\s+([а-я]{5,})\b", q)
        if count:
            patterns.append(r"\b\d+\s+" + count[1][:5])
        listing = re.search(r"\b(?:каких|какие|каким)\s+([а-я]{6,})\b", q)
        if listing:
            patterns.append(r"\b" + listing[1][:6] + r"\w*\s*:[^.]*;")
        for pattern in patterns:
            matches = [i for i, text in enumerate(self.details) if scores[i] >= 0.4 and re.search(pattern, text)]
            if len(matches) == 1:
                bonus[matches[0]] = max(bonus.get(matches[0], 0), 0.12)
        if housing_eligibility(q):
            # Отличаем условия предоставления места от тарифов и порядка подачи заявления.
            for i, text in enumerate(self.details):
                if (scores[i] >= 0.4 and "общежити" in text
                        and re.search(r"мест\w* предоставля\w+", text)
                        and not re.search(r"первоочередн|бесплатн", text)):
                    bonus[i] = max(bonus.get(i, 0), 0.14)
        return bonus
