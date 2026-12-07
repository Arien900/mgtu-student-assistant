# ИИ-ассистент студента МГТУ им. Г.И. Носова в ВКонтакте

Учебный командный проект: RAG-чат-бот, отвечающий на вопросы об обучении и студенческой жизни МГТУ
по собственной базе знаний. Бот не является официальным сервисом университета.

> Статус: черновик. Разделы со значком TODO заполняются по ходу проекта.

## Содержание репозитория
| Путь | Что внутри |
|---|---|
| `docs/01_task_and_scope.md` | Задача, аудитория, границы применения |
| `docs/02_requirements.md` | Требования и пользовательские сценарии |
| `docs/03_architecture.md` | Архитектура RAG, интерфейсы, стек |
| `docs/04_persona.md` | Образ ассистента |
| `docs/05_risks_and_limits.md` | Риски и ограничения |
| `docs/06_economics.md` | Экономическая целесообразность |
| `docs/07_roles.md` | Роли и задачи участников |
| `docs/ai_usage_log.md` | Журнал использования ИИ-инструментов |
| `docs/defense_plan.md` | План защиты |
| `data/` | База знаний (сырые и обработанные данные, описание источников) |
| `benchmark/` | Benchmark (100+ сценариев), результаты, методика оценки |
| `src/` | Исходный код бота и RAG |
| `tests/` | Тесты |

## Быстрый старт (предварительно, полная инструкция будет к 18 декабря)
1. Python 3.11+, [Ollama](https://ollama.com/download) (для этапа RAG; для каркаса бота не нужна).
2. Установить зависимости:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Скопировать `.env.example` в `.env`, вписать токен и ID сообщества: [`docs/vk_setup.md`](docs/vk_setup.md).
4. Запустить бота в ВК: `python -m src.vk_bot`
   или в консоли без ВК: `python -m src.console_chat`.
5. Проверить модели на CPU: `python scripts/check_models.py --pull` (см. [`docs/experiments.md`](docs/experiments.md)).
6. Тесты: `pip install -r requirements-dev.txt`, затем `python -m pytest -q`.
7. Построить индекс базы знаний: TODO (этап до 11 декабря).

## Команда
См. `docs/07_roles.md`.

## Правила работы
См. `CONTRIBUTING.md`.
