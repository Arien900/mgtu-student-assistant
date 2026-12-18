"""Проверка готовности к запуску бота: python scripts/doctor.py [--answer]

Проверяет по порядку всё, без чего бот не ответит, и для каждой проблемы печатает, как её исправить:
1. Python и зависимости.
2. Файл .env (токен не печатается, только факт наличия).
3. Ollama: сервер доступен, нужные модели скачаны.
4. База знаний: chunks.jsonl читается, индекс строится.
5. Сообщество ВК: токен действует, Long Poll включён, событие «Входящее сообщение» отмечено,
   сообщения сообщества и возможности ботов включены.
6. С ключом --answer: один настоящий вопрос через answer() и время ответа.

Код выхода 0 - всё готово, 1 - есть ошибки. Сеть компьютера не исследуется: скрипт обращается
только к Ollama по адресу из OLLAMA_URL и к api.vk.com.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"
_failed = False


def report(status: str, what: str, hint: str = "") -> None:
    global _failed
    if status == FAIL:
        _failed = True
    print(f"[{status}] {what}")
    if hint:
        print(f"       -> {hint}")


def check_python() -> bool:
    if sys.version_info < (3, 11):
        report(FAIL, f"Python {sys.version.split()[0]}", "нужен Python 3.11 или новее")
        return False
    try:
        import dotenv  # noqa: F401
        import requests  # noqa: F401
        import yaml  # noqa: F401
    except ImportError as exc:
        report(FAIL, f"нет зависимости: {exc.name}", "pip install -r requirements.txt")
        return False
    report(OK, f"Python {sys.version.split()[0]}, зависимости установлены")
    return True


def check_env(settings) -> None:
    if not (ROOT / ".env").exists():
        report(FAIL, ".env не найден", "скопируйте .env.example в .env и заполните (docs/vk_setup.md)")
        return
    if not settings.vk_group_token:
        report(FAIL, "VK_GROUP_TOKEN пустой", "вставьте ключ доступа сообщества в .env")
    if settings.vk_group_id <= 0:
        report(FAIL, "VK_GROUP_ID не задан", "число из адреса vk.com/club<ID>, без минуса")
    if settings.vk_group_token and settings.vk_group_id > 0:
        report(OK, f".env заполнен (сообщество {settings.vk_group_id}, токен задан)")
    report(
        OK,
        f"параметры RAG: модель {settings.llm_model}, эмбеддинги {settings.embedding_model}, "
        f"TOP_K={settings.top_k}, порог {settings.relevance_threshold}, база {settings.kb_version}",
    )
    if settings.relevance_threshold <= 0:
        report(WARN, "RELEVANCE_THRESHOLD=0: отказ по порогу выключен", "уберите строку из .env (по умолчанию 0.48)")


def check_ollama(settings) -> bool:
    import requests

    try:
        resp = requests.get(f"{settings.ollama_url}/api/tags", timeout=5)
        resp.raise_for_status()
        names = {m.get("name", "") for m in resp.json().get("models", [])}
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"Ollama недоступна по {settings.ollama_url} ({type(exc).__name__})",
               "запустите Ollama (значок в трее или команда: ollama serve)")
        return False
    ok = True
    for model in (settings.embedding_model, settings.llm_model):
        full = model if ":" in model else f"{model}:latest"
        if full in names or model in names:
            report(OK, f"модель {model} скачана")
        else:
            report(FAIL, f"модель {model} не скачана", f"ollama pull {model}")
            ok = False
    return ok


def check_kb(settings, ollama_ok: bool) -> None:
    from src import retriever

    try:
        chunks = retriever.load_chunks(retriever.CHUNKS_FILE)
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"база знаний не читается: {exc}", "python scripts/build_kb.py")
        return
    report(OK, f"база знаний: фрагментов {len(chunks)} ({retriever.CHUNKS_FILE.relative_to(ROOT)})")
    versions = {c.get("kb_version") for c in chunks}
    if versions != {settings.kb_version}:
        report(FAIL, f"KB_VERSION={settings.kb_version}, версии фрагментов {versions}",
               "Проверьте KB_VERSION в .env и пересоберите базу при необходимости.")
        return
    if not ollama_ok:
        report(WARN, "индекс не проверен: нет Ollama или моделей")
        return
    started = time.perf_counter()
    try:
        retriever.get_index(settings)
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"индекс не строится: {exc}")
        return
    report(OK, f"индекс готов за {time.perf_counter() - started:.1f} с")


def check_vk(settings) -> None:
    if not settings.vk_group_token or settings.vk_group_id <= 0:
        report(WARN, "ВК не проверен: .env не заполнен")
        return
    import requests

    def api(method: str, **params):
        params.update(access_token=settings.vk_group_token, v=settings.vk_api_version)
        data = requests.post(f"https://api.vk.com/method/{method}", data=params, timeout=15).json()
        if "error" in data:
            raise RuntimeError(f"{data['error'].get('error_code')}: {data['error'].get('error_msg')}")
        return data["response"]

    try:
        group = api("groups.getById", group_id=settings.vk_group_id)
        groups = group.get("groups", group) if isinstance(group, dict) else group
        name = groups[0].get("name", "?") if groups else "?"
        report(OK, f"токен действует, сообщество «{name}»")
    except Exception as exc:  # noqa: BLE001
        report(FAIL, f"токен не принят ВК ({exc})", "создайте новый ключ: Управление -> Работа с API (docs/vk_setup.md)")
        return
    try:
        lp = api("groups.getLongPollSettings", group_id=settings.vk_group_id)
        if not lp.get("is_enabled"):
            report(FAIL, "Long Poll API выключен", "Управление -> Работа с API -> Long Poll API -> Включено")
        else:
            report(OK, f"Long Poll включён (версия API {lp.get('api_version')})")
        if not (lp.get("events") or {}).get("message_new"):
            report(FAIL, "событие «Входящее сообщение» не отмечено", "Long Poll API -> Типы событий -> Входящее сообщение")
    except Exception as exc:  # noqa: BLE001
        report(WARN, f"настройки Long Poll не прочитаны ({exc})", "у ключа должно быть право «Управление сообществом»")
    try:
        settings_resp = api("groups.getSettings", group_id=settings.vk_group_id)
        if not settings_resp.get("messages"):
            report(FAIL, "сообщения сообщества выключены", "Управление -> Сообщения -> Включены")
        bots = settings_resp.get("bots_capabilities")
        if bots is not None and not bots:
            report(WARN, "возможности ботов выключены: не будет кнопок",
                   "Управление -> Сообщения -> Настройки для бота -> Возможности ботов: Включены")
    except Exception:  # noqa: BLE001
        pass  # необязательная проверка, право на неё есть не у каждого ключа


def check_answer() -> None:
    from src.assistant import answer

    question = "Как получить справку об обучении?"
    result = answer(question)
    if result.get("error"):
        report(FAIL, f"answer() вернул ошибку: {result['error']}")
        return
    if result.get("refused") or not result.get("sources"):
        report(FAIL, "На вопрос о справке получен отказ или ответ без источника")
        print(result["answer"][:600])
        return
    report(OK, f"answer() ответил за {result['latency_ms'] / 1000:.1f} с, источников: {len(result['sources'])}")
    print("       " + result["answer"].replace("\n", "\n       ")[:600])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answer", action="store_true", help="задать боту один настоящий вопрос")
    parser.add_argument("--no-vk", action="store_true", help="только локальная проверка Ollama и базы")
    args = parser.parse_args()
    if not check_python():
        return 1
    from src.config import settings

    if not args.no_vk:
        check_env(settings)
    ollama_ok = check_ollama(settings)
    check_kb(settings, ollama_ok)
    if not args.no_vk:
        check_vk(settings)
    if args.answer and ollama_ok and not _failed:
        check_answer()
    print()
    ready = "Локальная проверка пройдена. ВК не проверялся." if args.no_vk else "Всё готово: python -m src.vk_bot"
    print("Есть ошибки, исправьте пункты FAIL." if _failed else ready)
    return 1 if _failed else 0


if __name__ == "__main__":
    sys.exit(main())
