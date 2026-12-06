"""Диалог с ассистентом в консоли, без ВКонтакте.

Нужен для отладки и как запасной вариант демонстрации, если ВК подведёт.
Запуск из корня репозитория:

    python -m src.console_chat            # обычный режим
    python -m src.console_chat --debug    # дополнительно печатает весь dict ответа
"""
from __future__ import annotations

import json
import sys

from src.assistant import answer
from src.vk_bot import format_reply


def main() -> int:
    debug = "--debug" in sys.argv
    print("Консольный режим ассистента. Пустая строка или Ctrl+C: выход.\n")
    while True:
        try:
            q = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            return 0
        res = answer(q)
        print("\nБот:", format_reply(res))
        if debug:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"[{res['latency_ms']} мс]\n")


if __name__ == "__main__":
    sys.exit(main())
