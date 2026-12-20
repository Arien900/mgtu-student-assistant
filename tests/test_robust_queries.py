"""Проверки на искусственной базе. Никаких сетевых запросов."""
import pytest

from src import assistant
from src.grounding import live_data_limit, prefix_address, unsupported_excerpt
from src.query import Vocabulary, subject


def test_swap_uses_lexicon_and_preserves_codes():
    vocab = Vocabulary([{"text": "В читальном зале доступен сканер."}], [])
    assert vocab.clean("Добрый вечер! Где скаенр?") == "Где сканер?"
    assert vocab.clean("СКАЕНР скаенр-2 site.ru/скаенр") == "СКАЕНР скаенр-2 site.ru/скаенр"
    assert vocab.clean("сканер") == "сканер"


def test_ambiguous_swap_is_not_guessed():
    vocab = Vocabulary([{"text": "абвгд баавг"}], ["бвагд"])
    assert vocab.clean("бавгд") == "бавгд"


def test_rare_term_is_not_a_blanket_threshold_change():
    vocab = Vocabulary([{"text": "Семинар на кафедре"}, {"text": "Есть робототехника."}], [])
    assert vocab.bonuses("Где робототехника?", [0.51, 0.45]).keys() == {1}
    assert not vocab.bonuses("Где робототехника?", [0.51, 0.1])
    assert not vocab.bonuses("Где общежитие?", [0.61, 0.59])


def test_count_beats_examples_when_only_one_source_has_total():
    vocab = Vocabulary([{"text": "Ателье и мастерские."}, {"text": "Открыто 6 мастерских."}], [])
    assert vocab.bonuses("Сколько мастерских?", [0.59, 0.55])[1] > 0.04


def test_context_preserved_in_generation(fake_ollama):
    q = "Я заочник. Где взять справку об обучении?"
    result = assistant.answer(q)
    assert subject(q) == "Где взять справку об обучении?"
    assert not result["error"] and q in fake_ollama.answer_calls[-1][-1]["content"]


def test_short_topic_after_greeting_and_typo(fake_ollama):
    r = assistant.answer("Добрый вечер! Поратл")
    assert not r["refused"] and "Уточните" in r["answer"] and not fake_ollama.answer_calls


def test_unknown_person_does_not_get_a_random_excerpt(fake_ollama):
    r = assistant.answer("Кто такой Звездолётов?")
    assert r["refused"] and not r["sources"] and not fake_ollama.answer_calls


def test_prefix_requires_one_explicit_consistent_mapping():
    chunk = {"text": "Адреса: «7-» — площадь Мира, 22; «9-» — улица Дружбы, 7."}
    q = "В каком корпусе аудитории с префиксом 7-?"
    assert "площадь Мира, 22" in prefix_address(q, [chunk])[0]
    assert not prefix_address(q, [chunk, {"text": "«7-» — другой корпус."}])
    assert not prefix_address(q + " Или 9-?", [chunk])
    assert not prefix_address("Где аудитория 7-124?", [chunk])


@pytest.mark.parametrize("q", ["Когда прдиёт моя стипендия?", "Во склоько завтра пары у группы ИВ-10?",
                               "Кто наставник группы ОП-42?", "Во сколько закрывается спортзал в пятницу?"])
def test_missing_personal_data_and_hours(q, fake_ollama):
    result = assistant.answer(q)
    assert result["refused"] and not result["error"] and not fake_ollama.answer_calls


def test_valid_hours_not_blocked():
    assert not live_data_limit("Когда работает бассейн в субботу?", [{"text": "Бассейн в субботу с 10:00."}])


def test_excerpt_of_listing_not_an_application_instruction():
    assert unsupported_excerpt("Как записаться?", "Есть кружки и факультативы.")
    assert not unsupported_excerpt("Как записаться?", "Подайте заявление в личном кабинете.")


def test_deadline_gaps_require_explicit_deadline_question(fake_ollama):
    fake_ollama.reply = "Форму выдают в кабинете [1]. Сроки подачи не указаны."
    assert assistant.answer("Какие сроки подачи справки?")["refused"]
    assert not assistant.answer("Где оформляют справку об обучении?")["refused"]


def test_directory_continuation_does_not_hide_consultations():
    chunks = [dict(doc_id="a", chunk_id="a-2", text="Есть и список филиала."),
              dict(doc_id="b", chunk_id="b-1", text="Расписание консультаций."),
              dict(doc_id="a", chunk_id="a-1", text="Списки преподавателей доступны в справочнике.")]
    assert assistant._section_context("Перечень преподавателей филиала", chunks) == chunks[::-2]
    assert assistant._section_context("Где посмотреть консультации преподавателей филиала?", chunks) == chunks


def test_request_with_study_background_and_rate(monkeypatch, fake_ollama):
    from types import SimpleNamespace
    chunk = dict(chunk_id="x", text="Размер государственной социальной стипендии: "
                 "810 рублей для высшего образования и 510 рублей для среднего профессионального образования.")
    monkeypatch.setattr(assistant.retriever, "get_index", lambda *_: SimpleNamespace(chunks=[chunk]))
    reply = assistant.answer("Я заочница. Какой размер социальной стипендии для СПО?")
    assert "510" in reply["answer"] and "810" not in reply["answer"]
    assert "уточнить" in reply["answer"] and not fake_ollama.chat_calls


def test_hint_does_not_transfer_another_services_application_channel():
    from src.grounding import grounded_hint

    travel = {"text": "Для компенсации проезда обратитесь в бухгалтерию."}
    identity = {"text": "Для замены студенческого билета обратитесь в деканат."}
    mixed = "Для компенсации проезда обратитесь в деканат."
    assert not grounded_hint("Когда принимают заявления?", mixed, [identity], [travel, identity])
    assert grounded_hint("Когда принимают заявления?", travel["text"], [travel], [travel, identity])


def test_common_inflections_do_not_gain_rare_word_bonus():
    texts = ["Сведения в справке.", "Печать справки.", "Получить справку.",
             "Потеря справки.", "Плата за справку.", "Вход в здание."]
    vocab = Vocabulary([{"text": text} for text in texts], [])
    assert not vocab.bonuses("Где найти справки?", [0.55] * 5 + [0.57])


def test_background_only_removed_for_directory_queries():
    from src.query import factual_subject
    assert factual_subject("Я студентка. Где находится деканат?") == "Где находится деканат?"
    personal = "Я заочница. В какой кабинет мне подать заявление?"
    assert factual_subject(personal) == personal


def test_reordered_full_name_bonus_not_just_surname():
    vocab = Vocabulary([{"text": "Иван Сергеевич Луговой — лектор."},
                        {"text": "Олег Сергеевич Луговой — преподаватель."}], [])
    assert vocab.bonuses("Кто такой Луговой Иван Сергеевич?", [0.46, 0.53]) == {0: 0.14}


def test_directory_card_requires_matching_service():
    from src.grounding import explicit_fact
    card = {"text": "Типография. Адрес: Мира, 10, каб. 54."}
    assert explicit_fact("В каком кабинете типография?", [card]) == (card["text"], card)
    assert not explicit_fact("В каком кабинете бухгалтерия?", [card])
    assert not explicit_fact("В каком кабинете типография?", [card, card])


def test_password_recovery_requires_matching_portal():
    from src.grounding import explicit_fact
    card = {"text": "Для восстановления доступа к порталу обратитесь в службу поддержки."}
    assert explicit_fact("Потерял пароль портала", [card]) == (card["text"], card)
    assert not explicit_fact("Потерял пароль от почты", [card])


def test_housing_rights_do_not_mix_with_priority():
    from src.grounding import explicit_fact
    rule = {"text": "В общежитии места предоставляются слушателям на период занятий."}
    priority = {"text": "Льготы в общежитии предоставляются отдельным категориям."}
    assert explicit_fact("Кому положено общежитие?", [priority, rule]) == (rule["text"], rule)
    assert not explicit_fact("Кому положено бесплатное общежитие?", [priority, rule])


def test_unrelated_date_does_not_confirm_deadline():
    from src.grounding import missing_procedure, missing_deadline
    q = "Какие документы и сроки для участия в конкурсе рисунков?"
    assert missing_procedure(q, [{"text": "Конкурс рисунков."}, {"text": "Приказ от 12.05.2024"}])
    assert not missing_procedure(q, [{"text": "На конкурс подайте документы до 18 мая."}])
    assert missing_deadline("Дедлайн подачи?", "Есть форма. Нет сведений о дедлайне.")
    assert missing_procedure("Как записаться и какие документы нужны?", [{"text": "Есть хор."}])


def test_exam_slang_is_personal_only_when_asking_for_own_date():
    assert live_data_limit("Когда у меня экзы по истории?")
    assert not live_data_limit("Где посмотреть расписание на экзы?")


def test_site_is_bound_to_named_entry():
    from src.grounding import explicit_fact
    card = {"text": "Клуб «Парус» (sail.example.ru); студия «Свет» (light.example.ru)"}
    assert "light.example.ru" in explicit_fact("Какой сайт у «Свет»?", [card])[0]
    assert not explicit_fact("Какой сайт у «Маяк»?", [card])


def test_practice_location_uses_activity_not_department_name():
    from src.grounding import explicit_fact
    office = {"text": "Кафедра биологии. Практика."}
    site = {"text": "На базе в парке проходят биологическую практику."}
    assert explicit_fact("Где проходит биологическая практика?", [office, site]) == (site["text"], site)


def test_matching_table_label_outranks_other_examples():
    vocab = Vocabulary([{"text": "«9-» — школа."}, {"text": "«8-» — клуб."}], [])
    assert vocab.bonuses("Какой префикс 8-?", [0.59, 0.53]) == {1: 0.12}


def test_general_rule_cannot_establish_eligibility():
    from src.grounding import qualify_background
    text = "Заявки принимаются в мае. Для заочников срок тот же."
    assert "не подтверждена" in qualify_background(text, [{"text": "Подайте заявку в мае."}])
    assert qualify_background(text, [{"text": "В мае, включая заочников."}]) == text
