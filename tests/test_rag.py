"""Тесты RAG: поиск, порог, генерация, отказы и сбои. Ollama подменена (tests/conftest.py)."""
from __future__ import annotations

import json
from unittest.mock import Mock

import pytest
import requests

from src import llm, retriever
from src.assistant import answer
from src.llm import chat as ollama_chat
from src.messages import msg
from src.vk_bot import format_reply

CONTRACT_KEYS = {
    "answer", "refused", "sources", "retrieved", "context_chunk_ids", "error", "kb_version", "latency_ms",
    # п. 7 контракта
    "llm_model", "embedding_model", "top_k", "relevance_threshold",
}


def source_ids(res):
    return [s["chunk_id"] for s in res["sources"]]


# ---------- поиск ----------

def test_retrieved_sorted_with_rank_and_score_0_1():
    res = answer("Как получить справку?")
    ranks = [r["rank"] for r in res["retrieved"]]
    scores = [r["score"] for r in res["retrieved"]]
    assert ranks == list(range(1, len(ranks) + 1)) and len(ranks) == 3  # top_k из настроек
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert res["retrieved"][0]["chunk_id"] == "docs-t-01"
    assert all(set(r) == {"chunk_id", "score", "rank"} for r in res["retrieved"])


def test_index_cached_and_rebuilt_when_kb_changes(fake_ollama, monkeypatch):
    answer("справка")
    answer("стипендия")
    first = fake_ollama.embed_calls
    assert first == 3  # 1 раз база + 2 запроса: индекс не пересчитывался

    monkeypatch.setattr(retriever, "_index", None)  # «перезапуск бота»: индекс берётся из кэша
    answer("справка")
    assert fake_ollama.embed_calls == first + 1

    with retriever.CHUNKS_FILE.open("a", encoding="utf-8") as fh:  # база изменилась
        fh.write(json.dumps({"chunk_id": "new-01", "text": "Новый фрагмент про справки"}, ensure_ascii=False) + "\n")
    answer("справка")
    assert fake_ollama.embed_calls == first + 3  # пересчёт базы + запрос


# ---------- порог ----------

def test_below_threshold_refuses_without_llm(fake_ollama):
    res = answer("Напиши рецепт борща")
    assert res["refused"] is True and res["error"] is None
    assert res["answer"] == msg("no_data")
    assert res["retrieved"], "retrieved заполняется даже при отказе по порогу (п. 4)"
    assert res["context_chunk_ids"] == [] and res["sources"] == []
    assert fake_ollama.answer_calls == []  # модель для ответа не запускалась


def test_below_threshold_off_topic_gets_off_topic_message(fake_ollama):
    fake_ollama.topic_reply = "НЕТ"
    res = answer("Напиши рецепт борща")
    assert res["refused"] is True and res["answer"] == msg("off_topic") and res["context_chunk_ids"] == []


def test_topic_check_failure_falls_back_to_no_data(fake_ollama):
    fake_ollama.topic_reply = llm.LLMError("Ollama недоступна")
    res = answer("Напиши рецепт борща")
    assert res["refused"] is True and res["answer"] == msg("no_data")


def test_title_instead_of_answer_replaced_by_fragment(fake_ollama):
    fake_ollama.reply = "Справки [1]"
    res = answer("Как получить справку об обучении?")
    assert res["refused"] is False and "готовится три дня" in res["answer"]
    assert source_ids(res) == ["docs-t-01"]


def test_low_score_question_is_rewritten_and_found(fake_ollama):
    fake_ollama.rewrite_reply = "Сколько преподавателей работает в университете?"
    res = answer("скока учителей в шараге")
    assert res["refused"] is False
    assert res["retrieved"][0]["chunk_id"] == "staff-t-01"
    assert "то есть: Сколько преподавателей" in fake_ollama.answer_calls[0][-1]["content"]


def test_rewrite_failure_does_not_break_answer(fake_ollama):
    fake_ollama.rewrite_reply = llm.LLMTimeout("долго")
    res = answer("что-то непонятное")
    assert res["refused"] is True and res["error"] is None  # обычный отказ по порогу


# ---------- генерация ----------

def test_answer_with_sources_subset_of_context(fake_ollama):
    fake_ollama.reply = "Справку заказывают в личном кабинете [1], о доходах - в бухгалтерии [2]."
    res = answer("Как получить справку о доходах?")
    assert res["refused"] is False and res["error"] is None
    assert set(source_ids(res)) <= set(res["context_chunk_ids"])
    assert source_ids(res) == [res["context_chunk_ids"][0], res["context_chunk_ids"][1]]
    assert "[1]" not in res["answer"] and "в личном кабинете," in res["answer"]


def test_context_only_chunks_above_threshold():
    res = answer("Как получить справку об обучении?")
    passed = {r["chunk_id"] for r in res["retrieved"] if r["score"] >= 0.48}
    assert set(res["context_chunk_ids"]) == passed
    assert "stip-t-01" not in res["context_chunk_ids"]


def test_without_citations_first_context_chunk_is_source(fake_ollama):
    fake_ollama.reply = "Справку заказывают в личном кабинете."
    res = answer("Как получить справку об обучении?")
    assert source_ids(res) == [res["context_chunk_ids"][0]]


def test_citation_out_of_range_ignored(fake_ollama):
    fake_ollama.reply = "Ответ [9]."
    res = answer("Как получить справку об обучении?")
    assert source_ids(res) == [res["context_chunk_ids"][0]]


def test_no_data_marker_is_refusal(fake_ollama):
    fake_ollama.reply = "НЕТ_ДАННЫХ"
    res = answer("Сколько стоит справка?")
    assert res["refused"] is True and res["error"] is None
    assert res["answer"] == msg("no_data")
    assert res["sources"] == [] and res["context_chunk_ids"]  # модель запускалась, источников нет (п. 5)


def test_partial_refusal_keeps_hint_and_link_in_text(fake_ollama):
    fake_ollama.reply = "НЕТ_ДАННЫХ\nТочного числа преподавателей в базе нет, но списки есть по кафедрам [1]."
    res = answer("Сколько преподавателей работает?")
    assert res["refused"] is True and res["sources"] == []
    assert "Точного числа" in res["answer"] and "НЕТ_ДАННЫХ" not in res["answer"]
    assert "https://example.test/staff" in res["answer"] and msg("see_also") in res["answer"]


def test_off_topic_marker(fake_ollama):
    fake_ollama.reply = "ВНЕ_ТЕМЫ"
    res = answer("Какая стипендия у футболистов Реала?")
    assert res["refused"] is True and res["answer"] == msg("off_topic") and res["sources"] == []


def test_generation_prompt_has_fragments_and_question(fake_ollama):
    answer("Как получить справку об обучении?")
    system, user = fake_ollama.answer_calls[0]
    assert "НЕТ_ДАННЫХ" in system["content"] and "Магни" in system["content"]
    assert "[1] (источник «Справки»)" in user["content"] and "ВОПРОС: Как получить справку об обучении?" in user["content"]


def test_generation_timer_excludes_auxiliary_calls(monkeypatch):
    response = Mock(status_code=200)
    response.json.return_value = {"message": {"content": "Ответ"}, "eval_duration": 1_234_000}
    monkeypatch.setattr(llm.requests, "post", Mock(return_value=response))
    with llm.collect_generation_times() as samples:
        ollama_chat([{"role": "system", "content": llm.REWRITE_PROMPT}])
        ollama_chat(llm.build_messages("Вопрос", []))
    assert samples == [1_234_000]


# ---------- сбои ----------

def test_llm_timeout_gives_best_fragment_and_error(fake_ollama):
    fake_ollama.reply = llm.LLMTimeout("модель не ответила за 60 с")
    res = answer("Как получить справку об обучении?")
    assert res["refused"] is False, "сбой - не отказ (п. 2)"
    assert res["error"].startswith("LLMTimeout")
    assert "готовится три дня" in res["answer"] and msg("llm_timeout_fallback") in res["answer"]
    assert set(source_ids(res)) <= set(res["context_chunk_ids"])


def test_ollama_down_for_search(monkeypatch):
    def down(*a, **k):
        raise retriever.RetrievalError("Ollama недоступна")

    monkeypatch.setattr(retriever, "embed", down)
    res = answer("Как получить справку?")
    assert res["refused"] is False and "Ollama недоступна" in res["error"]
    assert res["answer"] == msg("error") and res["retrieved"] == []


def test_unexpected_exception_does_not_escape(monkeypatch):
    monkeypatch.setattr(retriever, "get_index", lambda cfg: 1 / 0)
    res = answer("Как получить справку?")
    assert res["refused"] is False and res["error"].startswith("ZeroDivisionError")


# ---------- контракт и лог ----------

@pytest.mark.parametrize("question", ["Как получить справку?", "рецепт борща", "", "привет", "x" * 5000])
def test_contract_fields_everywhere(question, isolated_settings):
    res = answer(question)
    assert set(res) == CONTRACT_KEYS
    assert res["kb_version"] == isolated_settings.kb_version
    assert res["llm_model"] == isolated_settings.llm_model
    assert res["embedding_model"] == isolated_settings.embedding_model
    assert res["top_k"] == 3 and res["relevance_threshold"] == 0.48
    if res["refused"]:
        assert res["sources"] == []


def test_log_has_new_fields(isolated_log_dir):
    answer("Как получить справку?")
    record = json.loads((isolated_log_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    for key in ("llm_model", "embedding_model", "top_k", "relevance_threshold", "retrieved", "question"):
        assert key in record


def test_reply_deduplicates_sources_of_one_document():
    res = {"answer": "Ответ.", "sources": [
        {"title": "Справки", "url": "https://example.test/docs", "chunk_id": "docs-t-01"},
        {"title": "Справки", "url": "https://example.test/docs", "chunk_id": "docs-t-02"},
    ]}
    assert format_reply(res).count("https://example.test/docs") == 1


# ---------- модуль llm ----------

@pytest.mark.parametrize("text,kind,rest", [
    ("НЕТ_ДАННЫХ", "no_data", ""),
    ("НЕТ_ДАННЫХ.", "no_data", ""),
    ("«НЕТ_ДАННЫХ»", "no_data", ""),
    ("НЕТ_ДАННЫХ\nНо есть списки [1].", "no_data", "Но есть списки [1]."),
    ("НЕТ_ДАННЫХ\nНет данных. Сроков нет [1].", "no_data", "Сроков нет [1]."),
    ("НЕТ_ДАННЫХ\nНет данных о сроках [1].", "no_data", "Нет данных о сроках [1]."),
    ("ВНЕ_ТЕМЫ", "off_topic", ""),
    ("Справку дают за три дня [1].", None, "Справку дают за три дня [1]."),
    ("Сведений о цене нет, НЕТ_ДАННЫХ о сроках.", None, "Сведений о цене нет, НЕТ_ДАННЫХ о сроках."),
])
def test_split_marker(text, kind, rest):
    assert llm.split_marker(text) == (kind, rest)


def test_strip_citations():
    assert llm.strip_citations("Три дня [1], в кабинете [2][3].") == "Три дня, в кабинете."


class _Resp:
    def __init__(self, status, data=None):
        self.status_code = status
        self._data = data or {}
        self.text = json.dumps(self._data)

    def json(self):
        return self._data


REAL_CHAT = llm.chat  # захвачено при импорте, до подмены в conftest


def _real_chat():
    return REAL_CHAT


def test_chat_http_errors_and_cpu_options(monkeypatch, isolated_settings):
    import dataclasses

    chat = _real_chat()
    sent = []

    def post(url, json=None, timeout=None):
        sent.append(json)
        return _Resp(200, {"message": {"content": " Ответ [1] "}})

    monkeypatch.setattr(requests, "post", post)
    assert chat([{"role": "user", "content": "q"}], isolated_settings) == "Ответ [1]"
    assert sent[0]["options"]["num_gpu"] == 0 and "think" not in sent[0] and sent[0]["keep_alive"]

    chat([{"role": "user", "content": "q"}], dataclasses.replace(isolated_settings, llm_model="qwen3:8b"))
    assert sent[1]["think"] is False

    def timeout(*a, **k):
        raise requests.Timeout("slow")

    monkeypatch.setattr(requests, "post", timeout)
    with pytest.raises(llm.LLMTimeout):
        chat([{"role": "user", "content": "q"}], isolated_settings)

    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(404))
    with pytest.raises(llm.LLMError, match="ollama pull"):
        chat([{"role": "user", "content": "q"}], isolated_settings)

    monkeypatch.setattr(requests, "post", lambda *a, **k: _Resp(200, {"message": {"content": "  "}}))
    with pytest.raises(llm.LLMError, match="пустой"):
        chat([{"role": "user", "content": "q"}], isolated_settings)


# ---------- сленг ----------

@pytest.mark.parametrize("query,expected", [
    ("скока преподов в унике воркает", ["сколько", "преподаватель", "университет", "работает"]),
    ("где моя общага", ["общежитие"]),
    ("стипуха когда", ["стипендия"]),
])
def test_normalize_query_expands_slang(query, expected):
    norm = retriever.normalize_query(query)
    assert all(word in norm for word in expected)
    assert query.split()[0] in norm  # исходные слова сохраняются


@pytest.mark.parametrize("query", ["забыл пароль", "уникальный партнёр", "парковка у корпуса"])
def test_normalize_query_no_false_slang(query):
    assert retriever.normalize_query(query) == query


# ---------- регрессии benchmark-100 (2026-12-14) ----------

@pytest.mark.parametrize("question,expected_part", [
    ("Портал", "что именно вас интересует"),
    ("Перевод", "какой перевод вы имеете в виду"),
])
def test_one_word_ambiguous_query_asks_for_clarification(question, expected_part, fake_ollama):
    fake_ollama.reply = "Этот ответ не должен вызываться."
    res = answer(question)

    assert res["refused"] is False
    assert expected_part in res["answer"].lower()
    assert res["retrieved"], "retrieval должен сохраняться для оценки benchmark"
    assert res["context_chunk_ids"] == []
    assert res["sources"] == []
    assert fake_ollama.chat_calls == [], "для неоднозначного слова LLM не должна угадывать или переписывать ответ"


@pytest.mark.parametrize("question,options", [
    ("Подскажите, где глянуть расписание", "занятий или экзаменов"),
    ("Хочу оформить справку", "об обучении, о доходах или об оплате"),
    ("Расскажите про общагу", "порядок заселения"),
])
def test_generic_queries_offer_choices_without_calling_llm(question, options, fake_ollama):
    result = answer(question)
    assert not result["refused"] and options in result["answer"]
    assert result["retrieved"] and not result["context_chunk_ids"] and not fake_ollama.chat_calls


@pytest.mark.parametrize("query,expected_terms", [
    ("Портал", ["образовательный", "каталог", "newlms", "доступ"]),
    ("Перевод", ["переход", "платного обучения", "бюджет", "другую специальность", "заявление"]),
])
def test_short_ambiguous_query_expansion(query, expected_terms):
    normalized = retriever.normalize_query(query).lower()
    assert all(term in normalized for term in expected_terms)


def test_translation_request_is_not_answered_from_retrieved_documents(fake_ollama):
    res = answer("Переведи на английский: мне нужна справка об обучении")

    assert res["refused"] is True
    assert "не выполняю перевод" in res["answer"].lower()
    assert res["retrieved"] == []
    assert fake_ollama.answer_calls == []


@pytest.mark.parametrize("natural_answer", [
    "Точных дат экзамена по математике в моей базе нет, но расписание экзаменов размещено на портале.",
    "Название должности ректора МГТУ в моей базе не указано, но есть раздел о структуре.",
    "Нет точных сведений о маршруте от главного корпуса до общежития №3 в моей базе.",
    "Нет точной информации о том, когда придёт стипендия на карту.",
    "Сроки подачи заявления в этом семестре не указаны в моей базе.",
])
def test_explicit_natural_language_no_data_sets_refused(natural_answer, fake_ollama):
    fake_ollama.reply = natural_answer
    res = answer("Как получить справку об обучении?")

    assert res["refused"] is True
    assert res["error"] is None
    assert res["sources"] == []
    assert res["answer"] == msg("no_data")  # в реплике нет ссылки на контекст


def test_natural_no_data_classifier_does_not_match_unrelated_negation():
    assert llm.classify("Сведений о цене нет, но расписание доступно [1].") is None
    assert llm.classify("Справку можно получить в личном кабинете [1].") is None


@pytest.mark.parametrize("partial_answer", [
    "Академическая стипендия составляет 3078 руб. [1] Информации о сроках выплаты в базе нет.",
    "Справку можно заказать в Центре единого окна [1]. Срок изготовления не указан, уточните при подаче.",
    "Пересдача проводится по графику кафедры [1]. Точной даты нет, её назначает преподаватель.",
    "Даты пересдач назначает кафедра, отдельного графика нет [1].",
])
def test_answer_with_caveat_is_not_refusal(partial_answer, fake_ollama):
    # Факты с источником + оговорка о недостающих деталях - это ответ, а не отказ.
    fake_ollama.reply = partial_answer
    res = answer("Как получить справку об обучении?")
    assert res["refused"] is False
    assert res["sources"]


@pytest.mark.parametrize("refusal", [
    "Нет точного числа преподавателей в университете в моей базе, но списки есть на сайте [1].",
    "К сожалению, в моей базе нет информации о стоимости общежития.",
    "Нет точного адреса Центра карьеры МГТУ в моей базе. Центр единого окна: пр. Ленина, 38 [1].",
])
def test_refusal_in_first_sentence_detected(refusal):
    assert llm.classify(refusal) == "no_data"


# ---------- словарь сленга data/slang.csv ----------

def test_slang_prefers_exact_then_longest_valid_prefix(monkeypatch):
    monkeypatch.setattr(retriever, "SLANG", {"преп": "короткая", "препод": "длинная"})
    monkeypatch.setattr(retriever, "SLANG_EXACT", {"препода": "точная"})
    assert retriever.normalize_query("препода преподами") == "препода точная преподами длинная"
    assert retriever.normalize_query("препарат преподобный") == "препарат преподобный"
    assert retriever.normalize_query("преподский") == "преподский длинная"


def test_slang_file_is_large_and_well_formed():
    import csv

    with retriever.SLANG_FILE.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = [r["key"] for r in rows]
    assert len(rows) >= 400
    assert len(keys) == len(set(keys)), "ключи словаря не должны повторяться"
    assert all(r["match"] in {"prefix", "exact"} and r["normal"] and r["category"] for r in rows)
    assert retriever.SLANG_FILE_ENTRIES == len(rows)


@pytest.mark.parametrize("query,expected", [
    ("скока стипухи платят первакам", ["стипендия", "первокурсник", "выплата"]),
    ("где деки игдит", ["деканат", "Институт горного дела и транспорта"]),
    ("завалил матан чо делать", ["академическая задолженность", "математический анализ", "что"]),
    ("как перевестись на бюджет с платки", ["перевод", "платное обучение"]),
    ("где взять справку для военкомата", ["военный учёт"]),
    ("есть ли вайфай в общаге", ["wi-fi", "общежитие"]),
    ("потерял студак", ["студенческий билет"]),
])
def test_slang_file_expands_student_words(query, expected):
    norm = retriever.normalize_query(query)
    assert all(word in norm for word in expected), norm


@pytest.mark.parametrize("query", ["Российская академия наук", "забыл пароль от почты на сайте"])
def test_slang_file_keeps_plain_words(query):
    norm = retriever.normalize_query(query).lower()
    assert "академический отпуск" not in norm
    assert "пароль доступ" not in norm


def test_search_limits_chunks_per_document(fake_ollama, isolated_settings):
    import dataclasses

    idx = retriever.get_index(isolated_settings)
    one = dataclasses.replace(isolated_settings, max_chunks_per_doc=1)
    hits = idx.search("справка о доходах и справка об обучении", 3, one)
    docs = [h.chunk["doc_id"] for h in hits]
    assert docs.count("docs-t") == 1 and len(hits) == 3
    assert [h.rank for h in hits] == [1, 2, 3]
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:]))
    unlimited = idx.search("справка о доходах и справка об обучении", 3,
                           dataclasses.replace(isolated_settings, max_chunks_per_doc=0))
    assert [h.chunk["doc_id"] for h in unlimited].count("docs-t") == 2


def test_garbled_mixed_script_answer_is_regenerated(fake_ollama):
    replies = iter(["Для специaleducationalного обучения пары с 8:30 [1].", "Справку заказывают в личном кабинете [1]."])
    fake_ollama.reply = lambda messages: next(replies)
    res = answer("Как получить справку об обучении?")
    assert "специ" not in res["answer"] and "личном кабинете" in res["answer"]
    from src import assistant
    assert not assistant._garbled("Портал newlms.magtu.ru и сайт https://magtu.ru/x, ЭБС Znanium")


def test_named_section_orders_context_without_changing_ranks(fake_ollama):
    fake_ollama.reply = "Справку о доходах выдаёт бухгалтерия [2]."
    result = answer("Кто выдаёт справку о доходах на странице «Справки»?")
    assert result["retrieved"][0]["chunk_id"] == "docs-t-02"
    assert result["context_chunk_ids"] == ["docs-t-01", "docs-t-02"]
    prompt = fake_ollama.answer_calls[0][-1]["content"]
    assert prompt.index("об обучении") < prompt.index("о доходах")
    assert not result["refused"] and source_ids(result) == ["docs-t-02"]


def test_named_section_does_not_borrow_other_facts(fake_ollama):
    fake_ollama.reply = llm.NO_DATA_MARKER
    result = answer('Есть ли сведения о стипендии в разделе "справки" про справку о доходах?')
    assert "stip-t-01" in [h["chunk_id"] for h in result["retrieved"]]
    assert "stip-t-01" not in result["context_chunk_ids"]
    assert "по итогам сессии" not in fake_ollama.answer_calls[0][-1]["content"]
    assert result["refused"] and not result["sources"]


@pytest.mark.parametrize("question", [
    "Что в разделе «Архив» и в разделе «Книги»?",
    "Как найти «Архив»?",
    "Что в разделе «Архивы»?",
    "Что на странице «Книги»?",
])
def test_uncertain_section_keeps_context(question):
    from src.assistant import _section_context

    chunks = [{"title": "Архив", "doc_id": "a", "chunk_id": "a-01"},
              {"title": "Книги", "doc_id": "b", "chunk_id": "b-01"}]
    assert _section_context(question, chunks) == chunks


def test_same_title_in_different_documents_keeps_context():
    from src.assistant import _section_context

    chunks = [{"title": "Приём", "doc_id": doc, "chunk_id": doc + "-01"} for doc in ("b", "a")]
    assert _section_context("Какие сроки в документе «Приём»?", chunks) == chunks
