"""Оценки 👍/👎: хранение, защита от накрутки и влияние на следующие ответы."""
from __future__ import annotations

import json

import src.assistant
from src import assistant, feedback
from src.vk_bot import VkBot, format_reply

Q = "Как получить справку об обучении?"


def _store():
    return feedback.get_store(src.assistant.settings.log_dir)


def test_store_counts_one_vote_per_person_and_survives_restart(tmp_path):
    store = feedback.FeedbackStore(tmp_path)
    for _ in range(5):  # один человек жмёт много раз - это один голос
        store.record(peer_id=1, rating="up", question=Q, answer="A")
    store.record(peer_id=2, rating="down", question="как получить справку об обучении", answer="A")
    st = store.stats(Q)
    assert (st.up, st.down) == (1, 1)
    assert st.bad_answers == ["A"]

    (tmp_path / "feedback.jsonl").open("a", encoding="utf-8").write("{битая строка\n")
    again = feedback.FeedbackStore(tmp_path).stats(Q)  # после перезапуска
    assert (again.up, again.down) == (1, 1)


def test_person_can_change_vote(tmp_path):
    store = feedback.FeedbackStore(tmp_path)
    store.record(peer_id=7, rating="down", question=Q, answer="A")
    store.record(peer_id=7, rating="up", question=Q, answer="A")
    st = store.stats(Q)
    assert (st.up, st.down) == (1, 0) and st.liked


def test_dislike_forces_new_answer_with_more_context(fake_ollama):
    first = assistant.answer_dialogue(Q, [])
    assistant.register_feedback(peer_id=1, rating="down", question=Q, result=first)
    fake_ollama.reply = "Справку об обучении заказывают в личном кабинете, она готовится три дня [1]."
    calls = len(fake_ollama.answer_calls)

    second = assistant.answer_dialogue(Q, [])

    assert len(fake_ollama.answer_calls) == calls + 1, "ответ с 👎 не должен браться из кэша"
    prompt = " ".join(m["content"] for m in fake_ollama.answer_calls[-1])
    assert "бесполезный" in prompt and first["answer"] in prompt
    assert second["feedback_retry"] is True
    assert len(second["retrieved"]) == src.assistant.settings.top_k + 1  # в тестовой базе 4 фрагмента
    assert second["answer"] != first["answer"]

    calls = len(fake_ollama.answer_calls)
    third = assistant.answer_dialogue(Q, [])  # новый ответ уже не тот, что не понравился: из кэша
    assert len(fake_ollama.answer_calls) == calls and third["answer"] == second["answer"]


def test_like_pins_answer_across_restart(fake_ollama):
    first = assistant.answer_dialogue(Q, [])
    assistant.register_feedback(peer_id=1, rating="up", question=Q, result=first)
    assistant.clear_cache()
    feedback.reset_store()  # перезапуск бота: кэш пуст, оценки читаются с диска
    calls = len(fake_ollama.answer_calls)

    again = assistant.answer_dialogue("как получить справку об обучении", [])

    assert len(fake_ollama.answer_calls) == calls
    assert again["answer"] == first["answer"] and again["sources"] == first["sources"]
    assert again["helpful_votes"] == 1
    assert "отметили полезным: 1" in format_reply(again)


def test_like_then_majority_dislike_revokes_pinned_answer(fake_ollama):
    first = assistant.answer_dialogue(Q, [])
    assistant.register_feedback(peer_id=1, rating="up", question=Q, result=first)
    assistant.register_feedback(peer_id=2, rating="down", question=Q, result=first)
    assistant.register_feedback(peer_id=3, rating="down", question=Q, result=first)
    calls = len(fake_ollama.answer_calls)
    assistant.answer_dialogue(Q, [])
    assert len(fake_ollama.answer_calls) == calls + 1


def test_refusals_do_not_show_helped_counter():
    text = format_reply({"answer": "Нет данных.", "refused": True, "sources": [], "helpful_votes": 3})
    assert "полезным" not in text


def test_benchmark_answer_ignores_feedback(fake_ollama):
    first = assistant.answer(Q)
    assistant.register_feedback(peer_id=1, rating="down", question=Q, result=first)
    calls = len(fake_ollama.answer_calls)
    res = assistant.answer(Q)
    prompt = " ".join(m["content"] for m in fake_ollama.answer_calls[-1])
    assert len(fake_ollama.answer_calls) == calls + 1
    assert "бесполезный" not in prompt and "feedback_retry" not in res


def test_bot_passes_full_result_to_feedback():
    seen = []
    bot = VkBot(src.assistant.settings, answer_fn=lambda q: {}, feedback_fn=lambda **kw: seen.append(kw))
    aid = bot._remember_answer(5, Q, "текст", {"answer": "текст", "sources": [{"url": "u"}]})
    bot._save_feedback(5, {"fb": "up", "id": aid})
    assert seen[0]["question"] == Q and seen[0]["result"]["sources"] == [{"url": "u"}]
    assert seen[0]["rating"] == "up"


def test_summary_lists_worst_questions(tmp_path):
    store = feedback.FeedbackStore(tmp_path)
    store.record(peer_id=1, rating="down", question="где столовая", answer="x")
    store.record(peer_id=2, rating="down", question="где столовая", answer="x")
    store.record(peer_id=1, rating="up", question=Q, answer="y")
    s = store.summary()
    assert (s["up"], s["down"], s["questions"]) == (1, 2, 2)
    assert s["worst"][0][0] == "где столовая"
    lines = [json.loads(l) for l in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
