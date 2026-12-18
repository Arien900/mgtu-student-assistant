"""Границы статической базы, проверка источников и доступности компонентов."""
from dataclasses import replace
from unittest.mock import Mock

import pytest
import requests

from src import assistant, retriever
from src.grounding import live_data_limit, valid_references
from src.vk_bot import VkBot


@pytest.mark.parametrize("question", [
    "Где смотреть переносы занятий?",
    "Выложили замены пар на сегодня?",
    "Будет ли отмена лекции?",
    "Во сколько у нас завтра пара?",
    "Когда у меня экзамен по химии?",
    "Почему мне не пришла стипендия на карту?",
    "Когда поступит стипуха за этот месяц?",
])
def test_no_live_data_when_search_has_a_near_match(question, fake_ollama):
    fake_ollama.rewrite_reply = "Стипендия"
    fake_ollama.reply = "Всё будет завтра [1]."
    result = assistant.answer(question)
    assert result["refused"] and result["retrieved"] and not result["error"]
    assert not result["sources"] and not result["context_chunk_ids"]
    assert not fake_ollama.answer_calls and "завтра" not in result["answer"]


@pytest.mark.parametrize("question", [
    "Когда выплачивают стипендию?",
    "Где посмотреть, когда у нас пары?",
    "Во сколько первая пара?",
    "Как заменить пропуск?",
    "Где находится экзаменационная комиссия?",
    "На какую карту перечисляется стипендия?",
    "Какой служебный телефон у заведующей кафедрой?",
])
def test_general_rule_still_available(question):
    assert live_data_limit(question, []) is None


def test_explicit_schedule_change_source_allows_answer():
    assert live_data_limit("Где публикуют замены пар?", [{"text": "Переносы занятий публикуют в журнале."}]) is None


def test_unknown_link_and_mixed_citations_are_rejected(fake_ollama):
    for text in ("Справка на https://example.invalid [1].", "Справка [1][98].", "Справка [0]."):
        fake_ollama.reply = text
        answer = assistant.answer("Где заказать справку?")
        assert "три дня" in answer["answer"] and "example.invalid" not in answer["answer"]
    assert valid_references("Адрес https://example.test/a [1].", [{"text": "https://example.test/a"}])


def test_clarification_not_replaced_with_fact(fake_ollama):
    fake_ollama.reply = "Уточните, какая справка нужна?"
    result = assistant.answer("Нужна архивная справка")
    assert result["answer"] == fake_ollama.reply and not result["sources"] and not result["refused"]


def test_digits_must_appear_in_cited_evidence():
    chunks = [{"text": "Для ВО установлена стипендия 3 078 рублей."},
              {"text": "На 1 курсе действуют особые условия."}]
    assert valid_references("1. Для ВО — 3078 рублей [1].", chunks)
    assert not valid_references("На 1 курсе ВО — 3078 рублей [1].", chunks)
    assert not valid_references("Для ВО — 3 079 рублей [1].", chunks)


def test_links_without_scheme_are_checked_against_the_source():
    chunks = [{"text": "Документы: magtu.ru/example/form", "source_url": "https://magtu.ru/example/"}]
    assert valid_references("Скачать можно на magtu.ru/example/form [1].", chunks)
    assert valid_references("Подробности на magtu.ru/example [1].", chunks)
    assert not valid_references("Заполните magtu.ru/example/other [1].", chunks)


def test_stated_name_requires_literal_evidence():
    chunks = [{"title": "Справочная служба", "text": "Заявки принимаются в личном кабинете."},
              {"text": "Второй сервис называется «Панель учёта»."}]
    assert valid_references('Служба называется "Справочная служба" [1].', chunks)
    assert valid_references("Сервис называется «Панель учета» [2].", chunks)
    assert not valid_references("Кабинет называется «Панель учёта» [1].", chunks)


def test_generated_name_without_evidence_uses_excerpt(fake_ollama):
    fake_ollama.reply = "Сервис называется «Мой личный документооборот» [1]."
    result = assistant.answer("Как называется сервис, в котором заказывают справку?")
    assert "Мой личный документооборот" not in result["answer"]
    assert "личном кабинете" in result["answer"] and result["sources"]


def test_no_data_hint_cannot_invent_room_number(fake_ollama):
    fake_ollama.reply = "НЕТ_ДАННЫХ\nУточните в кабинете 777 [1]."
    result = assistant.answer("Где заказать справку?")
    assert result["refused"] and "777" not in result["answer"]


def test_boot_retries_network_error(monkeypatch, isolated_settings):
    bot = VkBot(isolated_settings)
    bot.sleep = Mock()
    server = Mock(side_effect=[requests.Timeout(), {"server": "test", "key": "key", "ts": "123"}])
    monkeypatch.setattr(bot, "api", server)
    bot.poll_once = Mock()
    bot.run(lambda: bot.poll_once.called)
    assert server.call_count == 2 and bot.ts == "123"
    bot.sleep.assert_called_once_with(1)


def test_wrong_version_and_invalid_embeddings(tmp_path, isolated_settings):
    path = tmp_path / "kb.jsonl"
    path.write_text('{"chunk_id":"x","text":"test","kb_version":"before"}', encoding="utf-8")
    with pytest.raises(retriever.RetrievalError, match="KB_VERSION"):
        retriever.Index.build(replace(isolated_settings, kb_version="after"), path, tmp_path)
    for vector in ([], [0.0], [float("nan")], [float("inf")]):
        with pytest.raises(retriever.RetrievalError):
            retriever._normalize(vector)
    with pytest.raises(retriever.RetrievalError):
        retriever._dot([1], [1, 0])


@pytest.mark.parametrize("reply", ["НЕТ_ДАННЫХ\nПриходите завтра в 19:00.",
                                   "Нет точных данных. Но вам точно заплатят завтра.",
                                   "НЕТ_ДАННЫХ\nСпросите в кабинете 777 [99]."])
def test_unreferenced_hint_is_not_shown(reply, fake_ollama):
    fake_ollama.reply = reply
    result = assistant.answer("Где заказать справку?")
    assert result["refused"] and result["answer"] == assistant.msg("no_data")


def test_referenced_hint_still_discloses_missing_answer(fake_ollama):
    fake_ollama.reply = "НЕТ_ДАННЫХ\nСправку делают три дня [1]."
    result = assistant.answer("Где заказать справку?")
    assert result["refused"] and "три дня" in result["answer"]
    assert assistant.msg("no_data") in result["answer"]


def test_schedule_word_boundaries():
    assert live_data_limit("Когда можно посмотреть расписание?", []) is None
    assert live_data_limit("Когда можно прийти на занятие?", []) is None
    assert live_data_limit("Есть список замен пар?", [])


@pytest.mark.parametrize("question", [
    "В какой кабинет Центра карьеры мне точно можно прийти сегодня без уточнения?",
    "Работает ли сейчас Центр единого окна?",
    "Завтра меня примут в деканате?",
    "Можно сейчас зайти в бухгалтерию?",
    "Щас можно заглянуть в читальный зал библиотеки?",
])
def test_visit_requires_live_confirmation(question, fake_ollama):
    fake_ollama.reply = "Вас точно примут в аудитории 136 [1]."
    result = assistant.answer(question)
    assert result["refused"] and not result["error"]
    assert "уточните кабинет" in result["answer"] and "136" not in result["answer"]
    assert not result["sources"] and not result["context_chunk_ids"]
    assert not fake_ollama.answer_calls


@pytest.mark.parametrize("question", [
    "Как работает Центр карьеры по будням?",
    "В каком кабинете находится Центр единого окна?",
    "До скольки сегодня работает библиотека по графику?",
    "Как зайти в личный кабинет сегодня?",
    "Работает ли сейчас образовательный портал?",
    "Где посмотреть контакты деканата?",
])
def test_published_hours_and_online_access_remain_searchable(question):
    assert live_data_limit(question, []) is None


def test_known_live_limit_skips_query_rewrite(fake_ollama, monkeypatch, isolated_settings):
    monkeypatch.setattr(assistant, "settings", replace(isolated_settings, query_rewrite_below=1.0))
    result = assistant.answer("Профком сейчас открыт?")
    assert result["refused"] and result["retrieved"] and not result["error"]
    assert not fake_ollama.chat_calls


def test_private_phone_query_cannot_return_unrelated_public_number(fake_ollama):
    fake_ollama.reply = "Спросите по телефону +7 (000) 111-22-33 [1]."
    result = assistant.answer("Подскажите личный номер телефона сотрудника лаборатории")
    assert result["refused"] and not result["error"] and not result["sources"]
    assert "служебные контакты его подразделения" in result["answer"]
    assert not fake_ollama.chat_calls
