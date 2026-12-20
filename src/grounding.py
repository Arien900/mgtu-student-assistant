"""Проверки, не требующие ещё одного запроса к языковой модели."""
from __future__ import annotations

import re
from typing import Any

# Обычное расписание и расписание звонков не подтверждают изменения занятий.
_CHANGE = re.compile(r"\b(?:замен(?:а|ы|е|у|ой|ам|ами|ах)?|перенос\w*|перенес\w*|отмен\w*|изменени\w*)\b")
_CLASS = re.compile(r"\b(?:пар(?:а|ы|у|е|ой|ам|ах)?|заняти\w*|лекци\w*|расписани\w*|урок\w*)\b")
_PERSONAL = re.compile(r"\b(?:у меня|у нас|мо(?:й|я|е|ю|и|их|ей|его|ему|им|ем|ими)|наш(?:а|и|ей|его|у|ем|их)?|групп\w*)\b")
_PAYMENT = re.compile(r"\b(?:стипенди\w*|стипух\w*|стип[ауые]|выплат\w*)\b")
_TRANSFER = re.compile(r"\b(?:прид[еу]т|пришл\w*|поступ\w*|зачисл\w*|упад[еу]т|перевед\w*)\b")
_PRIVATE_PHONE = re.compile(
    r"\b(?:личн\w*|домашн\w*)\s+(?:телефон\w*|номер\w*\s+(?:мобильного\s+)?телефона)\b"
)
# График подразделения не подтверждает приём в конкретный день.
_VISIT_TIME = re.compile(r"\b(?:сегодня|завтра|послезавтра|сейчас|щас|прямо теперь|без уточнения|без звонка)\b")
_OFFICE = re.compile(
    r"\b(?:центр[аеу]?\s+(?:карьер\w*|единого окна)|деканат\w*|дирекци\w*|"
    r"приемн\w+\s+комисси\w*|бухгалтери\w*|отдел кадров|профком\w*|библиотек\w*|кабинет\s*№?\s*\d+)\b"
)
_VISIT = re.compile(
    r"\b(?:прийти|приду|приехать|подойти|зайти|попасть|заглянуть|принимают|принимает|"
    r"примут|примет|ведется прием|открыт[аоы]?|закрыт[аоы]?|работает|работают|будет работать)\b"
)
_LINK = re.compile(
    r"(?i)\b(?:https?://|www\.)[^\s<>«»\[\]]+|"
    r"(?<![\w@.-])(?:[a-z0-9-]+\.)+(?:ru|su|рф|edu|com|org|net)\b"
    r"(?:[/?#][^\s<>«»\[\]]*)?"
)
_CITE = re.compile(r"\[([0-9]+)\]")
_LIST_NUMBER = re.compile(r"(?m)^\s*[0-9]+[.)]\s+")
_NUMBER = re.compile(r"[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+(?![0-9])|[0-9]+")
_NAMED_QUOTE = re.compile(
    r'(?i)\b(?:называ(?:ется|ются|лся|лась|лось|лись)|под\s+названием)\s+(?:«([^»]+)»|"([^"]+)")'
)
_SCHOLARSHIP_KIND = re.compile(r"\b(академическ|социальн)\w*\s+(?:стипенди|стипух|стип[ау])\w*")
_SCHOLARSHIP_AMOUNTS = re.compile(
    r"\bгосударственной\s+(академическ|социальн)ой\s+стипендии:\s*"
    r"([0-9][0-9 \u00a0\u202f]*)\s+рублей\s+для\s+высшего\s+образования\s+и\s+"
    r"([0-9][0-9 \u00a0\u202f]*)\s+рублей\s+для\s+среднего\s+профессионального\s+образования",
    re.IGNORECASE,
)


def _numbers(text: str) -> set[str]:
    # 3 078 и 3078 — одна сумма. Нумерацию списка и ссылки отдельно проверяем.
    text = _LIST_NUMBER.sub("", _LINK.sub("", _CITE.sub("", text)))
    return {re.sub(r"\s+", "", part).lstrip("0") or "0" for part in _NUMBER.findall(text)}


def _links(text: str) -> set[str]:
    # Модель иногда пишет URL без схемы. Сравниваем адрес и путь, включая параметры.
    return {
        re.sub(r"(?i)^https?://", "", link).rstrip(".,;:!?)]").rstrip("/")
        for link in _LINK.findall(text)
    }


def _literal(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())


def scholarship_amount(question: str, chunks: list[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """Выбрать подписанную сумму из пар ВО/СПО для уточнения в диалоге."""
    q = question.casefold()
    kind = _SCHOLARSHIP_KIND.search(q)
    level = re.search(r"\b(ВО|СПО)\b", question)
    if not kind or not level or not re.search(r"\b(?:размер|сумм\w*|сколько)\b", q):
        return None
    if re.search(r"\b(?:повышен\w*|аспиран\w*|выплат\w*|курс\w*|или|и|вместо|при|если|без)\b", q):
        return None
    column = 2 if level[1] == "ВО" else 3
    amounts: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        for match in _SCHOLARSHIP_AMOUNTS.finditer(chunk["text"]):
            if match[1].casefold() == kind[1]:
                amount = "".join(match[column].split())
                amounts.setdefault(amount, chunk)
    if len(amounts) != 1:
        return None
    (amount, source), = amounts.items()
    formatted = f"{int(amount):,}".replace(",", " ")
    name = "академической" if kind[1] == "академическ" else "социальной"
    return f"Размер государственной {name} стипендии для {level[1]} составляет {formatted} руб.", source


def live_data_limit(question: str, chunks: list[dict[str, Any]] | None = None) -> str | None:
    """Границы статической базы. Проверку сведений о заменах делаем только с контекстом."""
    q = question.casefold().replace("ё", "е")
    if _PRIVATE_PHONE.search(q):
        return ("В моей базе нет личных телефонов. Для связи с сотрудником проверьте "
                "служебные контакты его подразделения на официальном сайте МГТУ.")
    if chunks is not None:
        group = re.search(r"\b[а-яa-z]{2,}-\d{1,4}(?:-\d+)*\b", q)
        if group and re.search(r"\b(?:куратор|староста|наставник)\w*", q):
            if not any(group[0] in _literal(c["text"]) for c in chunks):
                return ("В моей базе нет сведений о назначении для этой группы. "
                        "Назовите шифр группы в дирекции института или деканате.")
        if re.search(r"\b(?:закрыва|открыва|работает|режим работы|часы работы)", q):
            day = re.search(r"\b(?:понедельни|вторни|сред[ау]|четверг|пятниц|суббот|воскресен)", q)
            place = re.search(r"\b(?:библиот|столов|деканат|бассейн|спортзал|общежит)", q)
            if day and place and not any(
                place[0] in _literal(c["text"]) and re.search(r"\d{1,2}[:.]\d{2}\b|час(?:ов|а)?\b", c["text"])
                for c in chunks
            ):
                return "В моей базе нет подтверждённого графика работы этого места на указанный день."
    if (_VISIT_TIME.search(q) and _OFFICE.search(q) and _VISIT.search(q)
            and not re.search(r"\b(?:по графику|по расписанию|по опубликованному графику|обычно)\b", q)):
        return ("Не могу подтвердить, что вас примут в указанное время. "
                "Перед поездкой уточните кабинет и часы приёма у сотрудников подразделения "
                "по контактам на официальном сайте МГТУ.")
    if chunks is not None and _CLASS.search(q) and _CHANGE.search(q):
        if not any(_CLASS.search(s) and _CHANGE.search(s)
                   for c in chunks for s in [c["text"].casefold().replace("ё", "е")]):
            return ("В моей базе нет подтверждённых сведений о заменах и переносах занятий. "
                    "Уточните изменения в дирекции института или деканате.")
    if (_CLASS.search(q) or re.search(r"\b(?:экзамен\w*|экз[ыа]?)\b", q)) and _PERSONAL.search(q):
        if re.search(r"\b(?:во сколько|когда|сколько пар|какие пары|какая пара|какой парой)\b", q) and not re.search(
            r"\b(?:где|посмотреть|узнать|смотреть|проверить|найти)\b", q
        ):
            return ("Я не вижу ваше индивидуальное расписание. Точное время занятия или экзамена "
                    "проверьте в расписании своей группы.")
    if _PAYMENT.search(q) and _TRANSFER.search(q) and re.search(
        r"\b(?:когда|сегодня|завтра|в этом месяце|за этот месяц|мне|моя|мою|почему|какого числа)\b", q
    ):
        return ("У меня нет доступа к данным о зачислении конкретной выплаты. "
                "Дату поступления денег на вашу карту подтвердить не могу.")
    return None


def prefix_address(question: str, chunks: list[dict]) -> tuple[str, dict] | None:
    """Читаем явную пару «префикс» — адрес, не разбирая шифр конкретной аудитории."""
    q = _literal(question)
    if "префикс" not in q or not re.search(r"\b(?:аудитор|корпус)", q):
        return None
    labels = re.findall(r"(?<![\w-])\d+-(?!\w)", q)
    if len(labels) != 1 or len(re.findall(r"\d+", q)) != 1:
        return None
    label = labels[0]
    entries = {}
    for chunk in chunks:
        for value in re.findall(rf"«{re.escape(label)}»\s*—\s*([^;\n]+)", chunk["text"]):
            entries[value.rstrip(". ")] = chunk
    if len(entries) != 1:
        return None
    value, source = next(iter(entries.items()))
    return f"Для префикса «{label}» в справочнике указано: {value}.", source


def unsupported_excerpt(question: str, passage: str) -> bool:
    """При сбое генерации не выдавать справочное описание вместо инструкции."""
    q, text = _literal(question), _literal(passage)
    if re.search(r"\b(?:записа|зарегистрирова|поступить|вступить)", q):
        return not re.search(r"\b(?:запис|регистр|поступ|вступ|заяв|обрат|подат)", text)
    if re.search(r"\b(?:срок|дата|даты|дедлайн)\w*", q) and "документ" in q:
        return not ("документ" in text and re.search(r"\b(?:срок|дат|до |дн|числ)", text))
    return False


def qualify_background(text: str, evidence: list[dict]) -> str:
    """Не распространять общее правило на форму обучения без явного основания."""
    if any("заочн" in _literal(c["text"]) for c in evidence):
        return text
    parts = re.split(r"(?<=[.!?])\s+(?=[А-ЯЁ])", text)
    if len(parts) > 1 and not re.search(r"(?i)\bзаочн", parts[0]):
        for i, part in enumerate(parts[1:], 1):
            if re.match(r"(?i)(?:для )?заочн", part):
                return " ".join(parts[:i]) + " Для заочной формы применимость правила не подтверждена."
    return text


def explicit_fact(question: str, chunks: list[dict]) -> tuple[str, dict] | None:
    """Цитируем однозначную инструкцию или условие без соседних льгот и тарифов."""
    from src.query import housing_eligibility

    q = _literal(question)
    if re.search(r"\b(?:какой сайт|адрес сайта|где сайт|ссылка на сайт)\b", q):
        names = re.findall(r'«([^»]+)»', q)
        if len(names) == 1:
            sites = [(url, c) for c in chunks for item in c["text"].split(";")
                     if f"«{names[0]}»" in _literal(item)
                     for url in re.findall(r"(?<![@\w.-])(?:https?://)?[\w.-]+\.ru\b", item)]
            if len(sites) == 1:
                url, source = sites[0]
                return f"В справочнике для «{names[0]}» указан сайт {url}.", source
    location = re.search(r"\bгде (?:проходит|проводится) ([а-я]{6,}) практик", q)
    if location:
        # Упоминание специальности в названии кафедры не устанавливает место практики.
        candidates = [c for c in chunks if re.search(
            rf"(?:проход|провод)\w* [^.!?]{{0,55}}\b{location[1][:-2]}\w*[^.!?]{{0,40}}\bпрактик",
            _literal(c["text"]),
        )]
        if len(candidates) == 1:
            return candidates[0]["text"].strip(), candidates[0]
    if re.search(r"\b(?:и как|а также|сколько|почему|срок|документ|телефон|плат|почт|вайфай|wi-fi)", q):
        return None
    if housing_eligibility(q) and not re.search(r"\b(?:сирот|инвалид|иностран|семейн|льгот|местн)", q):
        pattern = r"мест\w* предоставля\w+[^.!?]+на период"
        topic = "общежити"
    elif "портал" in q and "парол" in q and re.search(r"\b(?:забыл|потерял|утерян)", q):
        pattern = r"восстановлени\w* доступа[^.!?]+обрат"
        topic = "портал"
    elif re.search(r"\b(?:аудитори|кабинет)", q) and not re.search(r"\d|расписан|занят|работает", q):
        # Ищем самостоятельную адресную карточку по названию службы.
        terms = {w[:7] for w in re.findall(r"[а-я]{8,}", q)
                 if not w.startswith(("аудитори", "кабинет", "наход", "располож", "подскаж", "универс"))}
        cards = [c for c in chunks if any(_literal(c["text"]).startswith(t) for t in terms)
                 and re.search(r"адрес:[^;]*\b(?:ауд|каб)\.?\s*\d", _literal(c["text"]))]
        if len(cards) == 1:
            return cards[0]["text"].strip(), cards[0]
        return None
    else:
        return None
    found = [c for c in chunks if topic in _literal(c["text"]) and re.search(pattern, _literal(c["text"]))]
    if len(found) == 1:
        return found[0]["text"].strip(), found[0]
    return None


def missing_procedure(question: str, chunks: list[dict]) -> bool:
    """Для составного запроса о подаче нужны подтверждения обоих условий."""
    q = _literal(question)
    if "документ" not in q:
        return False
    deadline = re.search(r"\b(?:срок|дедлайн)", q)
    registration = re.search(r"\b(?:записаться|зарегистрироваться)", q)
    if not (deadline or registration):
        return False
    evidence = " ".join(_literal(c["text"]) for c in chunks)
    if "конкурс" in q:
        evidence = " ".join(_literal(c["text"]) for c in chunks if "конкурс" in _literal(c["text"]))
    if deadline and not re.search(r"\b(?:срок|дат[ауые]|до \d|дней|дня|недел|месяц|ежегодно|\d{1,2}\.\d{2})", evidence):
        return True
    return bool(registration and not re.search(r"\b(?:записаться|запись|регистраци|регистриру|заполн)", evidence))


def missing_deadline(question: str, answer: str) -> bool:
    """Модель иногда сообщает о пропущенном сроке только после общей вводной фразы."""
    if not re.search(r"\b(?:срок|дат[ауые]|дедлайн)\w*", _literal(question)):
        return False
    return bool(re.search(
        r"\b(?:срок\w*|дат[ауы]|дедлайн\w*)\b[^.!?]{0,60}\b(?:не указаны?|не приведены?|отсутствуют|нет)\b"
        r"|\bнет (?:сведений|информации|данных)\b[^.!?]{0,60}\b(?:срок|дат[аеыу]|дедлайн)",
        _literal(answer),
    ))


def grounded_hint(question: str, hint: str, cited: list[dict], context: list[dict]) -> bool:
    """Не переносить условия из соседней карточки в совет после отказа.

    Ищем пары значимых слов, появившиеся только в непроцитированном фрагменте.
    Предлоги и окончания не влияют на сопоставление.
    """
    def pairs(text):
        stems = [w[:5] for w in re.findall(r"[а-я]{5,}", _literal(text))]
        return set(zip(stems, stems[1:]))

    if not cited:
        return False
    unsupported = pairs(hint) - pairs(question)
    for source in cited:
        unsupported.difference_update(pairs(source["text"]))
    return not any(unsupported & pairs(c["text"]) for c in context if c not in cited)


def valid_references(text: str, chunks: list[dict[str, Any]]) -> bool:
    """Проверить индексы, URL, цифры и явно заявленные названия в кавычках."""
    refs = _CITE.findall(text)
    if any(len(n) > 2 or not 1 <= int(n) <= len(chunks) for n in refs):
        return False
    links = _links(text)
    numbers = _numbers(text)
    names = {_literal(angular or straight) for angular, straight in _NAMED_QUOTE.findall(text)}
    if not links and not numbers and not names:
        return True
    evidence_links: set[str] = set()
    evidence_numbers: set[str] = set()
    evidence_text: list[str] = []
    for ref in refs:
        c = chunks[int(ref) - 1]
        title = c.get("title") or ""
        evidence_links.update(_links(c.get("source_url") or ""))
        evidence_links.update(_links(c["text"]))
        evidence_numbers.update(_numbers(" ".join((c["text"], title, c.get("updated_date") or ""))))
        evidence_text.extend((_literal(title), _literal(c["text"])))
    return (links <= evidence_links and numbers <= evidence_numbers
            and all(any(name in passage for passage in evidence_text) for name in names))


def stipend_query(question: str) -> bool:
    """Общий вопрос о размере без дат, назначения, особых условий и движения денег."""
    q = _literal(question)
    if not re.search(r"\b(?:стипенди[яию]|стипух[аиу]|стип[ауые])\b", q):
        return False
    rest = re.sub(
        r"\b(?:а|я|у|меня|мне|моя|моей|мою|какая|какой|какую|сколько|скока|размер|сумма|"
        r"подскажите|пожалуйста|сейчас|получаю|платят|именно|обычн\w*|базов\w*|государственн\w*|"
        r"стипенди[яию]|стипух[аиу]|стип[ауые]|академическ\w*|социальн\w*|"
        r"в|на|для|студент\w*|мгту|во|вузе?|спо|колледж\w*|бакалавриат\w*|специалитет\w*|магистратур\w*|"
        r"высш\w+|образовани\w*|средн\w+|профессиональн\w+)\b",
        "", q,
    )
    return not re.search(r"\w", rest)


def stipend_overview(question: str, chunks: list[dict[str, Any]]) -> tuple[str, list[dict]] | None:
    """Базовые ставки из таблицы, без вывода о личном праве на выплаты."""
    q = _literal(question)
    college = re.search(r"\b(?:спо|колледж\w*|средн\w+ профессиональн\w+)\b", q)
    higher = re.search(r"\b(?:во|вузе?|бакалавриат\w*|специалитет\w*|магистратур\w*|высш\w+)\b", q)
    lines, sources = [], []
    for stem, label in (("академическ", "Академическая"), ("социальн", "Социальная")):
        if ("социальн" in q or "академическ" in q) and stem not in q:
            continue
        rates = {}
        for chunk in chunks:
            for m in _SCHOLARSHIP_AMOUNTS.finditer(chunk["text"]):
                if m[1].casefold() == stem:
                    rates[tuple(int("".join(v.split())) for v in m.groups()[1:])] = chunk
        if len(rates) != 1:
            continue
        (vo, spo), source = next(iter(rates.items()))
        values = []
        if not college or higher:
            values.append(f"ВО — {vo:,} руб.".replace(",", " "))
        if not higher or college:
            values.append(f"колледж (СПО) — {spo:,} руб.".replace(",", " "))
        lines.append(label + ": " + ", ".join(values))
        if source not in sources:
            sources.append(source)
    if not lines:
        return None
    text = "Я не вижу ваших начислений. Базовые размеры стипендий по данным МГТУ:\n" + "\n".join(lines)
    if "социальн" in q and not (college or higher):
        text += "\nВас интересуют условия назначения или подача заявления?"
    elif not college and not higher:
        text += "\nВы учитесь в вузе или в колледже?"
    return text, sources
