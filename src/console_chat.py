"""Диалог с ассистентом в консоли, без ВКонтакте.

Нужен для отладки и как запасной вариант демонстрации, если ВК подведёт.
Запуск из корня репозитория:

    python -m src.console_chat            # обычный режим
    python -m src.console_chat --debug    # дополнительно печатает весь dict ответа

Как и в ВК, бот помнит последние реплики (можно уточнять: «а для СПО?»); «сброс» начинает новую тему.
"""
from __future__ import annotations

import json
import sys

from src.assistant import answer_dialogue
from src.dialogue import DialogueMemory
from src.messages import msg
from src.vk_bot import HELP_RE, RESET_RE, format_reply

PEER = 0  # в консоли один собеседник


def main() -> int:
    debug = "--debug" in sys.argv
    print("Консольный режим ассистента. «сброс» - новая тема, пустая строка или Ctrl+C - выход.\n")
    memory = DialogueMemory()
    while True:
        try:
            q = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            return 0
        if RESET_RE.match(q):
            memory.reset(PEER)
            print("\nБот:", msg("reset"), "\n")
            continue
        if HELP_RE.match(q):
            print("\nБот:", msg("help"), "\n")
            continue
        res = answer_dialogue(q, memory.get(PEER))
        memory.add_exchange(PEER, q, str(res.get("answer") or ""))
        print("\nБот:", format_reply(res))
        if debug:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"[{res['latency_ms']} мс]\n")


if __name__ == "__main__":
    sys.exit(main())
