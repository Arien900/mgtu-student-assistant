"""Генерация ответа локальной LLM через Ollama /api/chat (только CPU).

Модель отвечает строго по переданным фрагментам. Если ответа во фрагментах нет, она
возвращает маркер NO_DATA_MARKER, если вопрос не про учёбу и жизнь в МГТУ - OFF_TOPIC_MARKER.
Флаг refused по этим маркерам ставит код answer(), а не разбор свободного текста.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import re
from typing import Any

import requests

from src.config import Settings, settings

NO_DATA_MARKER = "НЕТ_ДАННЫХ"
OFF_TOPIC_MARKER = "ВНЕ_ТЕМЫ"
# Сколько Ollama держит модель в памяти после запроса. По умолчанию 5 минут, после чего первый
# вопрос ждёт загрузки модели (на слабом ПК до минуты). Бот держит её загруженной.
KEEP_ALIVE = "24h"

SYSTEM_PROMPT = f"""Ты Магни, неофициальный помощник студентов МГТУ им. Г. И. Носова (учебный прототип, не сервис университета).
Отвечаешь на вопросы студентов только по ФРАГМЕНТАМ из базы знаний, которые даны в сообщении пользователя.

Правила:
1. Используй только факты из фрагментов. Не добавляй от себя ни чисел, ни дат, ни адресов, ни имён, ни ссылок.
2. После каждого факта ставь номер фрагмента в квадратных скобках: [1] или [2][3].
3. Отвечай именно про то, о чём спросили. Названия сервисов, документов и подразделений воспроизводи как
   в источнике. Если в нём есть только описание или адрес, не придумывай отдельного названия.
   Если спрашивают про одно (например, Центр карьеры), а во фрагментах
   сведения про другое (например, Центр единого окна), это НЕ ответ: не подменяй одно другим, а начни ответ
   с {NO_DATA_MARKER} по правилу 6 или 7.
4. Если во фрагменте несколько чисел для разных категорий (ВО и СПО, академическая и социальная, обычная и
   повышенная стипендия), бери число именно для категории из вопроса и называй её. Бакалавриат и специалитет
   относятся к высшему образованию (ВО), Многопрофильный колледж — к среднему профессиональному образованию (СПО).
   Слова «обычная стипендия» означают базовый размер. Не меняй вид и периодичность выплаты.
   Повышенные выплаты для отдельных категорий не выдавай за обычные
   и не придумывай, за что они положены: перескажи условие ровно как во фрагменте или не упоминай его.
   Не ограничивай общее правило отдельным курсом или формой обучения без основания в источнике.
   Сохраняй указанные условия и исключения, включая необходимость входа в аккаунт или ограничение «при наличии».
5. Если вопрос не про учёбу, университет или студенческую жизнь, ответь ровно одним словом: {OFF_TOPIC_MARKER}
   Просьба выполнить учебное задание без вопроса о правилах, курсах или сервисах МГТУ тоже вне темы.
6. Если во фрагментах нет ответа и нет ничего полезного по теме, ответь ровно одним словом: {NO_DATA_MARKER}
7. Если точного ответа нет (например, спрашивают дату, время, цену, телефон или адрес, которых во фрагментах нет),
   но есть полезные связанные сведения (где посмотреть, куда обратиться именно по этому вопросу),
   первой строкой напиши {NO_DATA_MARKER},
   а со следующей строки скажи, каких сведений в базе нет, и дай связанные сведения со ссылками [n].
   Не предлагай контакты другого человека или подразделения просто потому, что они нашлись в базе.
   Так же поступай, если спрашивают про конкретную вещь (замены пар, полный комплект документов, точный срок,
   расписание конкретной группы), а во фрагментах есть только общее правило: не выдавай общее за ответ.
   Количество считай только по явному перечню во фрагменте и не называй число, которого там нет.
8. Если у короткого вопроса есть несколько обычных смыслов, задай один уточняющий вопрос без утверждений.
   Начни с «Уточните, пожалуйста» и назови варианты. Не выбирай смысл по первому фрагменту.
9. Если фрагменты противоречат друг другу, назови оба варианта со ссылками и скажи, что сведения расходятся.
   Не выбирай один вариант наугад. Если даты действия различаются, укажи период каждого варианта.
   Сведения за прошедший учебный год не подтверждают текущие сроки или часы. Если данных
   на запрошенный период нет, используй правило 7 и явно назови период доступных сведений.
10. Вопрос может быть разговорным или со сленгом («препод», «общага», «стипуха», «пары»): пойми смысл.

Стиль: по-русски, вежливо, 1-3 законченных предложения. Не повторяй вопрос и не добавляй примеры, если их не просили.
Обращайся только на «вы»: «обратитесь», «используйте», «посмотрите», никогда «обратись», «используй».
Отвечай полным предложением, а не одним словом, числом или ссылкой. Не пиши заголовки фрагментов как ответ.
Не упоминай «фрагменты» и «контекст»: для пользователя это «моя база».

Примеры (данные вымышленные, только для формата):
ФРАГМЕНТЫ: [1] Библиотека: читальный зал открыт с 9 до 18, кабинет 105. [2] Бассейн: запись у тренера.
ВОПРОС: во скока библиотека открывается?
ОТВЕТ: Читальный зал библиотеки открыт с 9 до 18, он находится в кабинете 105 [1].

ФРАГМЕНТЫ: [1] Бюро пропусков находится в корпусе 2, кабинет 10.
ВОПРОС: Где находится отдел кадров?
ОТВЕТ: {NO_DATA_MARKER}

ФРАГМЕНТЫ: [1] Профком находится в корпусе 1, кабинет 12. [2] Сайт профкома: profkom.example.
ВОПРОС: Какой адрес у студсовета?
ОТВЕТ: {NO_DATA_MARKER}
Адреса студсовета в моей базе нет, есть только сведения о профкоме.

ФРАГМЕНТЫ: [1] Расписание сессии публикуется в личном кабинете на портале.
ВОПРОС: Когда у меня экзамен по физике?
ОТВЕТ: {NO_DATA_MARKER}
Точных дат экзаменов по предметам в моей базе нет, но расписание сессии публикуется в личном кабинете на портале [1].

ФРАГМЕНТЫ: [1] Расписание занятий публикуется на сайте отдельно для каждого института.
ВОПРОС: Где смотреть переносы пар?
ОТВЕТ: {NO_DATA_MARKER}
Про переносы и замены пар в моей базе ничего нет. Само расписание занятий публикуется на сайте отдельно для каждого института [1].

ФРАГМЕНТЫ: [1] Взнос за спортзал: 500 рублей для студентов и 900 рублей для сотрудников.
ВОПРОС: Сколько стоит спортзал?
ОТВЕТ: Для студентов взнос за спортзал 500 рублей, для сотрудников 900 рублей [1]."""

REWRITE_PROMPT = (
    "Перепиши вопрос студента МГТУ им. Носова (Магнитогорск) понятным литературным русским языком: "
    "раскрой сленг, сокращения и опечатки (препод - преподаватель, уник/универ - университет, "
    "общага - общежитие, стипуха - стипендия, пары - занятия, хвосты - академические задолженности, "
    "физра - физкультура, сем - семестр). Не отвечай на вопрос и ничего не добавляй. "
    "Выведи только переписанный вопрос одной строкой."
)

_CITATION_RE = re.compile(r"\[(\d{1,2})\]")


class LLMError(RuntimeError):
    """Модель недоступна, не успела ответить или вернула пустой ответ."""


class LLMTimeout(LLMError):
    pass


_generation_samples: ContextVar[list[int] | None] = ContextVar("generation_samples", default=None)


@contextmanager
def collect_generation_times():
    """Собрать eval_duration Ollama для генерации по базе в пределах одного вопроса."""
    samples: list[int] = []
    token = _generation_samples.set(samples)
    try:
        yield samples
    finally:
        _generation_samples.reset(token)


def build_context(chunks: list[dict[str, Any]]) -> str:
    parts = []
    for n, chunk in enumerate(chunks, 1):
        meta = f"источник «{chunk.get('title') or 'без названия'}»"
        if chunk.get("updated_date"):
            meta += f", обновлено {chunk['updated_date']}"
        parts.append(f"[{n}] ({meta}) {chunk['text']}")
    return "\n\n".join(parts)


def build_messages(
    question: str,
    chunks: list[dict[str, Any]],
    rewritten: str | None = None,
    history: list[dict[str, str]] | None = None,
    avoid_answer: str | None = None,
) -> list[dict[str, str]]:
    """Собрать сообщения модели; история помогает понять реплики, но не является источником фактов."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if avoid_answer:
        messages.append({
            "role": "system",
            "content": (
                "Раньше на этот вопрос был дан ответ, который пользователи отметили как бесполезный:\n"
                f"«{avoid_answer.strip()[:800]}»\n"
                "Не повторяй его. Заново внимательно прочитай все фрагменты, ответь точнее и конкретнее "
                "и сошлись на нужный фрагмент. Если во фрагментах ответа нет, честно скажи об этом."
            ),
        })
    if history:
        messages.append({
            "role": "system",
            "content": (
                "Ниже история диалога. Используй её только для понимания местоимений, "
                "уточнений и того, к чему относится текущий вопрос. История не является "
                "достоверной базой фактов: факты для ответа бери только из фрагментов "
                "базы знаний, приведённых в текущем сообщении. Если в истории есть факт, "
                "но его нет во фрагментах, не повторяй его как подтверждённый."
            ),
        })
        for item in history[-8:]:
            role = item.get("role")
            content = (item.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content[:1500]})
    user = f"ФРАГМЕНТЫ:\n{build_context(chunks)}\n\nТЕКУЩИЙ ВОПРОС: {question}"
    if rewritten and rewritten.lower() != question.lower():
        user += f"\n(то есть: {rewritten})"
    messages.append({"role": "user", "content": user})
    return messages


FOLLOWUP_RE = re.compile(
    r"^(?:а\s+(?:что|где|когда|сколько|как|это|там|если|для|он|она|они|"
    r"сегодня|завтра|сейчас)|почему|зачем|там|тогда|туда|это|они|он|она)\b",
    re.IGNORECASE,
)


FOLLOWUP_PROMPT = (
    "Ты преобразуешь короткую реплику в самостоятельный поисковый запрос для справочного "
    "ассистента университета. Возьми из ПОСЛЕДНЕГО вопроса пользователя, что именно он спрашивал "
    "(размер, срок, адрес, порядок, документы) и о каком предмете, и замени только то, что уточняет "
    "новая реплика. Сохрани указанные день, время и другие ограничения из новой реплики. "
    "Сленг переводи в обычные слова. Не отвечай и не добавляй фактов. "
    "Если новая реплика не связана с историей, верни её без изменений. "
    "Выведи только один вопрос на русском языке."
)
# Примеры на вымышленных данных: показывают, что сохраняется из прошлого вопроса.
FOLLOWUP_EXAMPLES = [
    (
        "user: скока платят стипуху?\nassistant: Академическая стипендия для бакалавриата 2 000 рублей [1].",
        "а для магистров?",
        "Какой размер стипендии для магистратуры?",
    ),
    (
        "user: Где находится деканат энергетического института?\nassistant: В корпусе 3, кабинет 101 [1].",
        "а когда он работает?",
        "Какой график работы деканата энергетического института?",
    ),
    (
        "user: Как оформить академический отпуск?\nassistant: Нужно подать заявление в деканат [1].",
        "какие нужны документы?",
        "Какие документы нужны для оформления академического отпуска?",
    ),
]


def resolve_followup(
    question: str,
    history: list[dict[str, str]],
    cfg: Settings = settings,
) -> str:
    """Преобразовать зависимую реплику в самостоятельный поисковый запрос."""
    q = question.strip()
    words = re.findall(r"[A-Za-zА-Яа-яЁё0-9-]+", q)
    if not history or (len(words) > 3 and not FOLLOWUP_RE.search(q)):
        return q
    recent = []
    for item in history[-6:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            recent.append(f"{role}: {content[:700]}")
    if not recent:
        return q
    messages = [{"role": "system", "content": FOLLOWUP_PROMPT}]
    for history_text, reply, resolved_example in FOLLOWUP_EXAMPLES:
        messages += [
            {"role": "user", "content": f"ИСТОРИЯ:\n{history_text}\n\nНОВАЯ РЕПЛИКА: {reply}"},
            {"role": "assistant", "content": resolved_example},
        ]
    messages.append({"role": "user", "content": "ИСТОРИЯ:\n" + "\n".join(recent) + "\n\nНОВАЯ РЕПЛИКА: " + q})
    try:
        resolved = chat(messages, cfg, temperature=0.0, max_tokens=70).strip().strip("«»\"'")
    except LLMError:
        return q
    resolved = resolved.splitlines()[0].strip() if resolved else q
    if not resolved or len(resolved) > 300 or resolved.lower() == q.lower():
        return q
    return resolved


TOPIC_PROMPT = (
    "Ты фильтр вопросов для помощника студентов университета. Ответь ДА, если вопрос хоть как-то связан "
    "с университетом или жизнью студента: учёба, занятия, группы, кураторы, преподаватели, экзамены, документы, "
    "стипендии и деньги студента, корпуса и аудитории, столовая, общежитие, практика, сервисы вуза, мероприятия. "
    "Ответь НЕТ, если вопрос совсем не про это (погода, курс валют, рецепты, политика, развлечения) "
    "или если просят выполнить задание вместо студента без вопроса о конкретных курсах или правилах вуза. "
    "Ответь одним словом: ДА или НЕТ."
)


# Примеры для фильтра: на коротких вопросах без них модель иногда считает столовую или кураторов «не темой».
TOPIC_EXAMPLES = [
    ("Сколько стоит обед в столовой?", "ДА"),
    ("Кто куратор моей группы?", "ДА"),
    ("Где общага?", "ДА"),
    ("Какая погода завтра?", "НЕТ"),
    ("Курс евро на сегодня", "НЕТ"),
    ("Посоветуй сериал", "НЕТ"),
    ("Напиши за меня программу для рисования графика", "НЕТ"),
]


def is_on_topic(question: str, cfg: Settings = settings) -> bool:
    """Вопрос про учёбу и вуз? Нужно, чтобы на «рецепт борща» не отвечать «уточните в деканате».

    При сбое модели считаем вопрос тематическим (тогда пользователь получит обычный отказ no_data).
    """
    messages = [{"role": "system", "content": TOPIC_PROMPT}]
    for example, label in TOPIC_EXAMPLES:
        messages += [{"role": "user", "content": example}, {"role": "assistant", "content": label}]
    messages.append({"role": "user", "content": question})
    try:
        text = chat(messages, cfg, temperature=0.0, max_tokens=3)
    except LLMError:
        return True
    return not text.strip().upper().startswith("НЕТ")


def rewrite_query(question: str, cfg: Settings = settings) -> str:
    """Переписать разговорный вопрос литературно, чтобы поиск нашёл нужный фрагмент."""
    messages = [{"role": "system", "content": REWRITE_PROMPT}, {"role": "user", "content": question}]
    text = chat(messages, cfg, temperature=0.0, max_tokens=60)
    return text.strip().strip("«»\"'").partition("\n")[0].strip()


def chat(
    messages: list[dict[str, str]],
    cfg: Settings = settings,
    *,
    temperature: float = 0.1,
    max_tokens: int | None = None,
) -> str:
    """Отправить диалог модели и вернуть текст ответа."""
    options: dict[str, Any] = {"num_gpu": 0, "temperature": temperature, "num_ctx": cfg.llm_num_ctx}
    if max_tokens:
        options["num_predict"] = max_tokens
    if cfg.llm_num_threads > 0:
        options["num_thread"] = cfg.llm_num_threads
    payload: dict[str, Any] = {
        "model": cfg.llm_model,
        "messages": messages,
        "stream": False,
        "options": options,
        "keep_alive": KEEP_ALIVE,
    }
    if cfg.llm_model.lower().startswith("qwen3"):
        payload["think"] = False  # режим рассуждений у Qwen3 сильно замедляет ответ на CPU
    try:
        resp = requests.post(f"{cfg.ollama_url}/api/chat", json=payload, timeout=cfg.llm_timeout_s)
    except requests.Timeout as exc:
        raise LLMTimeout(f"модель {cfg.llm_model} не ответила за {cfg.llm_timeout_s} с") from exc
    except requests.RequestException as exc:
        raise LLMError(f"Ollama недоступна ({cfg.ollama_url}): {exc}") from exc
    if resp.status_code == 404:
        raise LLMError(f"модель {cfg.llm_model} не найдена: выполните `ollama pull {cfg.llm_model}`")
    if resp.status_code != 200:
        raise LLMError(f"Ollama /api/chat вернула {resp.status_code}: {resp.text[:200]}")
    try:
        data = resp.json()
        text = (data.get("message") or {}).get("content") or ""
    except ValueError as exc:
        raise LLMError("Ollama вернула не JSON") from exc
    text = text.strip()
    if not text:
        raise LLMError("модель вернула пустой ответ")
    samples = _generation_samples.get()
    duration = data.get("eval_duration")
    if samples is not None and messages and messages[0]["content"] == SYSTEM_PROMPT and type(duration) is int and duration >= 0:
        samples.append(duration)
    return text


def split_marker(text: str) -> tuple[str | None, str]:
    """Определить маркер или явное сообщение о нехватке данных.

    Помимо служебного маркера учитываем устойчивые формулировки модели вроде
    «в моей базе не указано» / «нет точных сведений». В таком случае сохраняем
    весь текст как пояснение к отказу, не теряя полезные ссылки и оговорки.
    """
    kind = classify(text)
    if kind is None:
        return None, text
    marker = OFF_TOPIC_MARKER if kind == "off_topic" else NO_DATA_MARKER
    stripped = text.strip().lstrip("«»\"'*").strip()
    if stripped.upper().startswith(marker):
        rest = stripped[len(marker):].lstrip(" .:!-—\n«»\"'*").strip()
    else:
        rest = stripped
    # Маркер, повторённый словами отдельной фразы («Нет данных. ...»),
    # но не «Нет данных о сроках ...».
    rest = re.sub(r"^нет\s+данных\s*(?:[.!:]\s*|$)", "", rest, flags=re.IGNORECASE)
    return kind, rest

def warm_up(cfg: Settings = settings) -> None:
    """Загрузить модель в память заранее (пустой запрос без генерации)."""
    try:
        requests.post(
            f"{cfg.ollama_url}/api/generate",
            json={"model": cfg.llm_model, "keep_alive": KEEP_ALIVE, "options": {"num_gpu": 0}},
            timeout=max(cfg.llm_timeout_s, 120),
        )
    except requests.RequestException:
        pass  # прогрев необязателен: при первом вопросе модель загрузится сама


def classify(text: str) -> str | None:
    """Вернуть тип отказа по маркеру или явной формулировке о нехватке сведений.

    Не считаем отказом произвольное упоминание «нет» в середине ответа. Проверяем
    только устойчивые формулировки, явно сообщающие, что запрошенных данных нет.
    """
    head = text.strip().strip("«»\"'.!*").upper()
    if head.startswith(OFF_TOPIC_MARKER):
        return "off_topic"
    if head.startswith(NO_DATA_MARKER) or head.replace(" ", "_").startswith(NO_DATA_MARKER):
        return "no_data"

    # Естественные формулировки отказа ищем только в ПЕРВОЙ фразе ответа: «В моей базе нет
    # сведений о ...». Оговорка после фактов («... 3078 руб. [1] Сроки выплаты не указаны»)
    # - это полезный ответ с источником, а не отказ: иначе источники пропадут, а метрики
    # засчитают правильный ответ как отказ.
    first = _first_sentence(text)
    grounded = bool(_CITATION_RE.search(first))
    natural_no_data = (
        r"\bв\s+(?:моей\s+)?базе\s+(?:знаний\s+)?(?:нет|не\s+(?:указан\w*|приведен\w*|содерж\w*))",
        r"^(?:к\s+сожалению,?\s+)?нет\s+(?:точн\w+\s+|надёжн\w+\s+|надежн\w+\s+)?"
        r"(?:информац\w*|сведен\w*|данн\w*|числ\w*|количеств\w*)",
        r"\b(?:не\s+указан\w*|не\s+приведен\w*|не\s+содерж\w*|отсутству\w*)\b.{0,80}\bв\s+(?:моей\s+)?базе\b",
        # «Нет точного адреса Центра карьеры МГТУ в моей базе.» (benchmark 2026-12-17, q040)
        r"^(?:к\s+сожалению,?\s+)?нет\s+.{0,100}\bв\s+(?:моей\s+)?базе\b",
    )
    if any(re.search(p, first, flags=re.IGNORECASE) for p in natural_no_data):
        return "no_data"
    # Самый широкий шаблон («точных дат ... нет») - только если в первой фразе нет ссылки на фрагмент.
    loose = (
        r"\b(?:точн\w*\s+)?(?:дат[а-я]*|срок[а-я]*|маршрут[а-я]*|фио|перечн\w*|перечень|комплект)\b"
        r".{0,120}\b(?:нет|не\s+указан\w*|не\s+приведен\w*|не\s+содерж\w*)\b"
    )
    if not grounded and re.search(loose, first, flags=re.IGNORECASE):
        return "no_data"
    return None


def _first_sentence(text: str) -> str:
    """Первая фраза ответа (без маркдауна в начале)."""
    body = text.strip().lstrip("«»\"'*-• ").strip()
    m = re.search(r"[.!?](?:\s*\[\d+\])*\s+(?=[А-ЯЁA-Z])", body)
    return body[: m.end()].strip() if m else body


def cited_numbers(text: str, n_chunks: int) -> list[int]:
    """Номера фрагментов [n], на которые сослалась модель, в порядке первого упоминания."""
    seen: list[int] = []
    for m in _CITATION_RE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_chunks and n not in seen:
            seen.append(n)
    return seen


def strip_citations(text: str) -> str:
    """Убрать [n] из текста для пользователя (источники бот показывает отдельным списком)."""
    text = _CITATION_RE.sub("", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.replace(NO_DATA_MARKER, "").replace(OFF_TOPIC_MARKER, "").strip()
