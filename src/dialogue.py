"""Память диалога VK-бота: последние реплики каждого пользователя.

Зачем ограничения:
- TTL: если человек вернулся через час с новым вопросом, старая тема не должна путать поиск
  («а где он находится?» через час относится уже не к деканату);
- лимит пользователей: память не растёт бесконечно, при переполнении забываются самые давние диалоги;
- лимит реплик: в промпт модели попадает только несколько последних обменов (CPU, короткий контекст).
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Callable

HISTORY_TTL_S = 30 * 60   # через 30 минут тишины диалог начинается заново
MAX_PEERS = 1000          # столько последних собеседников помним одновременно
MAX_MESSAGES = 8          # четыре последних обмена «вопрос - ответ»
MAX_CHARS = 1500          # длинные ответы в истории обрезаются


class DialogueMemory:
    def __init__(
        self,
        ttl_s: float = HISTORY_TTL_S,
        max_peers: int = MAX_PEERS,
        max_messages: int = MAX_MESSAGES,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.ttl_s = ttl_s
        self.max_peers = max_peers
        self.max_messages = max_messages
        self.clock = clock
        self._items: OrderedDict[int, tuple[float, list[dict[str, str]]]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, peer_id: int) -> list[dict[str, str]]:
        """Копия истории собеседника; устаревшая история забывается."""
        with self._lock:
            item = self._items.get(peer_id)
            if item is None:
                return []
            updated, messages = item
            if self.clock() - updated > self.ttl_s:
                del self._items[peer_id]
                return []
            return list(messages)

    def add_exchange(self, peer_id: int, question: str, answer: str) -> None:
        with self._lock:
            _, messages = self._items.pop(peer_id, (0.0, []))
            messages = messages + [
                {"role": "user", "content": question[:MAX_CHARS]},
                {"role": "assistant", "content": answer[:MAX_CHARS]},
            ]
            self._items[peer_id] = (self.clock(), messages[-self.max_messages:])
            while len(self._items) > self.max_peers:
                self._items.popitem(last=False)  # самый давний собеседник

    def reset(self, peer_id: int) -> None:
        with self._lock:
            self._items.pop(peer_id, None)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
