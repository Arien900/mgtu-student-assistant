"""VK-бот сообщества на Bots Long Poll API.

Long Poll не требует белого IP и открытых портов: бот сам опрашивает сервер ВК.
Запуск из корня репозитория:

    python -m src.vk_bot

Остановка: Ctrl+C. Настройка сообщества и токена: docs/vk_setup.md.
"""
from __future__ import annotations

import logging
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import requests

from src.assistant import answer
from src.config import Settings, settings
from src.messages import msg

API_URL = "https://api.vk.com/method/"
VK_MESSAGE_LIMIT = 4096  # максимальная длина одного сообщения ВК
SAFE_CHUNK = 4000        # режем с запасом
LONGPOLL_WAIT = 25       # секунд ожидания событий на сервере ВК

log = logging.getLogger("vk_bot")


class VkApiError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(f"VK API error {code}: {message}")
        self.code = code
        self.message = message


# Понятные подсказки для частых ошибок настройки (коды из документации VK API)
_HINTS = {
    5: "Неверный или отозванный токен. Создайте новый ключ доступа сообщества (docs/vk_setup.md, шаг 3).",
    15: "Нет доступа. Проверьте права ключа: нужны «сообщения сообщества» и «управление сообществом».",
    27: "Используется ключ пользователя вместо ключа сообщества.",
    100: "Неверный параметр. Проверьте VK_GROUP_ID (число без минуса и без 'club').",
    901: "Пользователь не разрешил сообщения от сообщества (он должен сначала написать сам).",
}


def split_message(text: str, limit: int = SAFE_CHUNK) -> list[str]:
    """Разбить длинный ответ на части не длиннее limit, по возможности по абзацам/строкам."""
    text = text.strip()
    if not text:
        return []
    parts: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        parts.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        parts.append(text)
    return parts


def format_reply(result: dict[str, Any]) -> str:
    """Превратить результат answer() в текст сообщения: ответ + источники."""
    text = (result.get("answer") or "").strip() or msg("error")
    sources = result.get("sources") or []
    if sources:
        lines = []
        for s in sources[:3]:
            title = (s.get("title") or "").strip()
            url = (s.get("url") or "").strip()
            lines.append(f"• {title} {url}".strip() if title else f"• {url}")
        text += "\n\n" + msg("sources_header") + "\n" + "\n".join(lines)
    return text


class VkBot:
    def __init__(
        self,
        cfg: Settings,
        answer_fn: Callable[[str], dict[str, Any]] = answer,
        session: requests.Session | None = None,
    ):
        self.cfg = cfg
        self.answer_fn = answer_fn
        self.http = session or requests.Session()
        self.server = self.key = self.ts = None
        # LLM на CPU обрабатывает запросы по одному; очередь не блокирует опрос ВК.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="answer")

    # ---------- VK API ----------
    def api(self, method: str, **params: Any) -> Any:
        params.update(access_token=self.cfg.vk_group_token, v=self.cfg.vk_api_version)
        resp = self.http.post(API_URL + method, data=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            err = data["error"]
            raise VkApiError(int(err.get("error_code", 0)), str(err.get("error_msg", "")))
        return data["response"]

    def refresh_server(self, keep_ts: bool = False) -> None:
        info = self.api("groups.getLongPollServer", group_id=self.cfg.vk_group_id)
        self.server, self.key = info["server"], info["key"]
        if not keep_ts or self.ts is None:
            self.ts = info["ts"]

    def send(self, peer_id: int, text: str) -> None:
        for part in split_message(text) or [msg("error")]:
            self.api("messages.send", peer_id=peer_id, message=part, random_id=random.randint(1, 2**31 - 1))

    def typing(self, peer_id: int) -> None:
        try:
            self.api("messages.setActivity", peer_id=peer_id, type="typing")
        except Exception:  # индикатор «печатает» необязателен
            pass

    # ---------- Обработка ----------
    def handle_message(self, message: dict[str, Any]) -> None:
        peer_id = message.get("peer_id") or message.get("from_id")
        if not peer_id:
            return
        text = (message.get("text") or "").strip()
        try:
            if not text and message.get("attachments"):
                reply = msg("non_text_message")
            else:
                self.typing(peer_id)
                reply = format_reply(self.answer_fn(text))
        except Exception:
            log.exception("Ошибка при формировании ответа")
            reply = msg("error")
        try:
            self.send(peer_id, reply)
            log.info("Ответ отправлен peer_id=%s (%d симв.)", peer_id, len(reply))
        except Exception:
            log.exception("Не удалось отправить сообщение peer_id=%s", peer_id)

    def process_updates(self, updates: list[dict[str, Any]]) -> None:
        for upd in updates:
            if upd.get("type") != "message_new":
                continue
            message = (upd.get("object") or {}).get("message") or {}
            if message.get("out"):
                continue
            log.info("Входящее сообщение от %s: %r", message.get("from_id"), (message.get("text") or "")[:80])
            self.pool.submit(self.handle_message, message)

    def poll_once(self) -> None:
        resp = self.http.get(
            self.server,
            params={"act": "a_check", "key": self.key, "ts": self.ts, "wait": LONGPOLL_WAIT},
            timeout=LONGPOLL_WAIT + 10,
        )
        resp.raise_for_status()
        data = resp.json()
        failed = data.get("failed")
        if failed == 1:          # история устарела: берём новый ts
            self.ts = data["ts"]
        elif failed == 2:        # истёк key
            self.refresh_server(keep_ts=True)
        elif failed == 3:        # потеряна информация: всё заново
            self.refresh_server()
        else:
            self.ts = data.get("ts", self.ts)
            self.process_updates(data.get("updates") or [])

    def run(self) -> None:
        self.refresh_server()
        log.info("Бот запущен (сообщество %s). Остановка: Ctrl+C", self.cfg.vk_group_id)
        backoff = 1
        while True:
            try:
                self.poll_once()
                backoff = 1
            except requests.RequestException as exc:
                log.warning("Сеть недоступна (%s). Повтор через %d с", exc, backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                try:
                    self.refresh_server(keep_ts=True)
                except Exception:
                    pass


def check_config(cfg: Settings) -> list[str]:
    problems = []
    if not cfg.vk_group_token:
        problems.append("VK_GROUP_TOKEN пустой: создайте .env по образцу .env.example (docs/vk_setup.md).")
    if cfg.vk_group_id <= 0:
        problems.append("VK_GROUP_ID не задан: укажите числовой ID сообщества без минуса.")
    return problems


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    problems = check_config(settings)
    if problems:
        for p in problems:
            log.error(p)
        return 2
    bot = VkBot(settings)
    try:
        bot.run()
    except VkApiError as exc:
        log.error("%s. %s", exc, _HINTS.get(exc.code, "См. docs/vk_setup.md."))
        return 1
    except KeyboardInterrupt:
        log.info("Остановлено пользователем")
    finally:
        bot.pool.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
