# Benchmark (заполняет QA)

Файл сценариев: `benchmark/scenarios.csv` (TODO). Минимум 100 сценариев.

Колонки: `id, question, category, in_kb, reference_answer_or_criteria, expected_doc_id, expected_chunk_ids,
retrieved_chunk_ids, bot_answer, refused, correct, faithful, hallucination, refusal_ok, notes`

Категории: `area_<название области>`, `paraphrase`, `ambiguous`, `needs_chunk_search`, `not_in_kb`,
`off_topic`, `insufficient_or_conflict`.

Методика оценки (TODO): определение релевантности, значение k, правила оценки correct/faithful/hallucination,
кто и как проверяет, порядок разметки разными людьми.
