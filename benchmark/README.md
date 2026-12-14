# Benchmark

Файл сценариев: `benchmark/scenarios.csv`. Цель: не менее 100 сценариев (сейчас 41 черновой, см. статус в `README.md`).
Методика оценки (что считать фрагментом, как размечается релевантность, k, метрики, правила `correct` / `faithful` /
`hallucination` / `refusal_ok`) описана в [`docs/evaluation_method.md`](../docs/evaluation_method.md). Здесь только формат файла.

## Колонки
`id, question, category, in_kb, reference_answer_or_criteria, expected_doc_id, expected_chunk_ids,
retrieved_chunk_ids, bot_answer, refused, correct, faithful, hallucination, refusal_ok, notes`

- Колонки составления (`id` ... `expected_chunk_ids`) заполняет автор вопроса по источнику, а не по ответу нейросети.
- Колонки прогона (`retrieved_chunk_ids`, `bot_answer`, `refused`) заполняет скрипт прогона.
- Колонки разметки (`correct`, `faithful`, `hallucination`, `refusal_ok`) заполняет QA после прогона.
- Несколько `chunk_id` в одной ячейке разделяются `;` без пробелов.

## Категории
`area_<область>` (10 областей), `paraphrase`, `ambiguous`, `needs_chunk_search`, `not_in_kb`, `off_topic`,
`insufficient_or_conflict`.

## Предлагаемое распределение 100 сценариев (предложение лида, QA вправе изменить)
| Категория | Сценариев | Комментарий |
|---|---|---|
| `area_*` | 40 (по 4 на область) | прямые вопросы по базе |
| `paraphrase` | 15 | переформулировки вопросов из `area_*` |
| `needs_chunk_search` | 10 | ответ в одном конкретном фрагменте среди похожих |
| `ambiguous` | 8 | см. решение по оценке в `docs/03_architecture.md` |
| `not_in_kb` | 15 | вопросы о МГТУ, ответа нет в версии базы; отсутствие проверено |
| `off_topic` | 7 | не про МГТУ |
| `insufficient_or_conflict` | 5 | данных мало или источники расходятся |
| **Итого** | **100** | отказов около четверти: достаточно, чтобы доля галлюцинаций была не случайной |

Вопросы категории `not_in_kb` удобно брать из независимого списка вопросов студентов (см. метрику полноты базы
в `docs/01_task_and_scope.md`): те из них, на которые база не отвечает, одновременно дают и пробелы базы, и сценарии отказа.

## Правила
1. Каждому сценарию `in_kb=no` перед прогоном подтверждается отсутствие ответа в данной версии базы (`KB_VERSION`),
   в `notes` записывается, где искали.
2. Результаты привязаны к `kb_version` и `TOP_K` прогона. Файл с результатами финального прогона не перезаписывается:
   копия сохраняется как `benchmark/results_<kb_version>_<дата>.csv`.
3. Эталоны проверяет второй человек (см. раздел 8 методики).

## Какая версия базы соответствует файлу

Текущий `benchmark/scenarios.csv` в `main` рассчитан на базу **v0.1** из `data/processed/chunks.jsonl`.
Перед прогоном используйте одну и ту же версию кода и базы: скрипт сохраняет `kb_version` и Git commit в JSON-метаданных.

Черновик `scenarios_100_draft_2026-12-13.csv` и независимый список `independent_questions_v0.1.csv` также сверены с идентификаторами чанков базы v0.1. Черновик на 100 сценариев не заменяет основной `scenarios.csv`, пока QA не проверит и не утвердит его.


## Запуск

После установки зависимостей и запуска Ollama с моделями `bge-m3` и `qwen2.5:7b`:

```bash
python scripts/run_benchmark.py
python scripts/calc_metrics.py benchmark/results_v0.1_YYYY-MM-DD.csv
```

Unit-тесты benchmark не запускают Ollama: тестовая функция ответа внедряется явно. Сам скрипт прогона по умолчанию использует реальный RAG через `src.assistant.answer()`.
