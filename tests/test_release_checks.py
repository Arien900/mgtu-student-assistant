"""Проверки изоляции диалогов, ссылок и доставки без сети и Ollama."""
import json
from unittest.mock import Mock

import pytest
import requests

from src import assistant, feedback, llm, retriever
from src.messages import msg
from src.vk_bot import VkApiError, VkBot

Q = "Как получить справку об обучении?"
HISTORY = [
    {"role": "user", "content": "Где получить справку?"},
    {"role": "assistant", "content": "В личном кабинете."},
]


@pytest.mark.parametrize("rating", ["up", "down"])
def test_followup_feedback_is_local_even_after_restart(monkeypatch, fake_ollama, rating):
    monkeypatch.setattr(llm, "resolve_followup", lambda *args: Q)
    question = "А где это?"
    first = assistant.answer_dialogue(question, HISTORY)
    assert first["retrieved"] and first["contextual"]
    assistant.register_feedback(peer_id=7, rating=rating, question=question, result=first)
    assistant.clear_cache()
    feedback.reset_store()
    assert feedback.get_store(assistant.settings.log_dir).stats(question) is None
    other = assistant.answer_dialogue(question, [])
    assert other["refused"] and not other.get("cached")


@pytest.mark.parametrize("failure", [False, True])
def test_same_search_text_is_not_proof_of_independence(monkeypatch, fake_ollama, failure):
    resolve = Mock(return_value=Q, side_effect=RuntimeError() if failure else None)
    monkeypatch.setattr(llm, "resolve_followup", resolve)
    fake_ollama.reply = "Первый ответ [1]."
    first = assistant.answer_dialogue(Q, HISTORY)
    fake_ollama.reply = "Второй ответ [1]."
    other = assistant.answer_dialogue(Q, [])
    again = assistant.answer_dialogue(Q, HISTORY)
    assert first["answer"] != other["answer"]
    assert len(fake_ollama.answer_calls) == 3 and not again.get("cached")


def test_legacy_feedback_does_not_influence_new_answers(isolated_log_dir):
    isolated_log_dir.mkdir(exist_ok=True)
    old = {"question": Q, "answer": "Старый диалог", "peer_id": 1, "rating": "down"}
    (isolated_log_dir / "feedback.jsonl").write_text(json.dumps(old), encoding="utf-8")
    assert feedback.FeedbackStore(isolated_log_dir).stats(Q) is None


def test_overlong_question_never_reaches_model(fake_ollama):
    result = assistant.answer_dialogue("я" * (assistant.settings.max_question_chars + 1), HISTORY)
    assert not result["retrieved"] and not fake_ollama.chat_calls


@pytest.mark.parametrize("ref", ["", "[99]"])
def test_unreferenced_claim_not_attributed_to_first_document(fake_ollama, ref):
    fake_ollama.reply = f"Справку оформят через 25 дней {ref}."
    result = assistant.answer(Q)
    assert "25 дней" not in result["answer"]
    assert "три дня" in result["answer"]
    assert result["answer"].startswith(msg("found_in_kb"))
    assert result["sources"][0]["chunk_id"] == result["context_chunk_ids"][0]


def test_rejected_rewrite_does_not_reach_prompt(fake_ollama, monkeypatch):
    from dataclasses import replace
    monkeypatch.setattr(assistant, "settings", replace(assistant.settings, query_rewrite_below=1.0))
    fake_ollama.rewrite_reply = "Какая завтра погода?"
    assistant.answer(Q)
    assert fake_ollama.rewrite_reply not in fake_ollama.answer_calls[-1][-1]["content"]


def test_failed_optional_search_preserves_initial_evidence(fake_ollama, monkeypatch, isolated_settings):
    from dataclasses import replace

    monkeypatch.setattr(assistant, "settings", replace(isolated_settings, query_rewrite_below=1.0))
    fake_ollama.rewrite_reply = "Где заказать справку?"
    search = retriever.Index.search

    def fail_on_rewrite(index, query, *args):
        if query == fake_ollama.rewrite_reply:
            raise retriever.RetrievalError("тестовый сбой повторного поиска")
        return search(index, query, *args)

    monkeypatch.setattr(retriever.Index, "search", fail_on_rewrite)
    result = assistant.answer(Q)
    assert not result["error"] and not result["refused"] and result["sources"]


def test_empty_quoted_rewrite_is_ignored(fake_ollama):
    fake_ollama.rewrite_reply = "«»"
    assert llm.rewrite_query(Q) == ""


def test_resolved_topic_used_for_clarification_and_answer(monkeypatch, fake_ollama):
    monkeypatch.setattr(llm, "resolve_followup", lambda *args: Q)
    result = assistant.answer_dialogue("Портал?", HISTORY)
    assert result["contextual"] and result["sources"]
    prompt = fake_ollama.answer_calls[-1][-1]["content"]
    assert "Портал?" in prompt and Q in prompt


@pytest.mark.parametrize("question", [
    "А для студентов Многопрофильного колледжа?",
    "А завтра до скольки там принимают?",
])
def test_long_dependent_replica_reaches_resolver(question, fake_ollama):
    fake_ollama.reply = "Где получить справку об обучении студенту колледжа?"
    assert llm.resolve_followup(question, HISTORY) == fake_ollama.reply
    assert question in fake_ollama.chat_calls[-1][-1]["content"]


@pytest.mark.parametrize("reply", ["А для СПО?", "А для студентов Многопрофильного колледжа?"])
def test_education_followup_keeps_the_subject_and_category(reply, monkeypatch, fake_ollama):
    resolve = Mock(side_effect=AssertionError("Уровень уже однозначно указан"))
    monkeypatch.setattr(llm, "resolve_followup", resolve)
    prior = "Сколько платят академическую стипендию студенту ВО?"
    history = [{"role": "user", "content": prior}, {"role": "assistant", "content": "Сведения для ВО."}]
    fake_ollama.reply = "Академическую стипендию назначают по итогам сессии [1]."
    result = assistant.answer_dialogue(reply, history)
    assert result["contextual"] and not result["error"] and not result["refused"]
    resolve.assert_not_called()
    prompt = fake_ollama.answer_calls[-1]
    assert len(prompt) == 2
    assert "Сколько платят академическую стипендию студенту СПО?" in prompt[-1]["content"]


def test_education_followup_reads_the_amount_for_the_requested_level(monkeypatch, fake_ollama):
    from types import SimpleNamespace

    chunk = {
        "chunk_id": "test-amount",
        "text": "Размер государственной академической стипендии: "
                "700 рублей для высшего образования и 450 рублей для среднего профессионального образования.",
        "source_url": "https://example.test/amounts",
    }
    index = SimpleNamespace(search=lambda *args: [retriever.Hit(chunk, 0.9, 1)])
    monkeypatch.setattr(retriever, "get_index", lambda *args: index)
    history = [{"role": "user", "content": "Какой размер академической стипендии для ВО?"}]
    result = assistant.answer_dialogue("А для студентов Многопрофильного колледжа?", history)

    assert result["contextual"] and not result["refused"] and not result["error"]
    assert "450 руб." in result["answer"] and "700" not in result["answer"]
    assert result["sources"][0]["chunk_id"] == chunk["chunk_id"]
    assert result["context_chunk_ids"] == [chunk["chunk_id"]] and not fake_ollama.chat_calls


def test_only_original_peer_can_vote():
    record = Mock()
    bot = VkBot(assistant.settings, feedback_fn=record)
    aid = bot._remember_answer(10, Q, "ответ", {"answer": "ответ"})
    assert not bot._save_feedback(11, {"id": aid, "fb": "up"})
    record.assert_not_called()


@pytest.mark.parametrize("exc", [VkApiError(6, "temporary"), requests.Timeout()])
def test_retry_keeps_identifier_and_does_not_repeat_delivered_parts(exc):
    bot = VkBot(assistant.settings)
    bot.sleep = Mock()
    bot.api = Mock(side_effect=[1, exc, 2])
    bot.send(5, "я" * 4100)
    calls = bot.api.call_args_list
    assert len(calls) == 3
    assert calls[0].kwargs["message"] != calls[1].kwargs["message"]
    assert calls[1].kwargs == calls[2].kwargs


def test_failed_send_not_counted_or_added_to_memory():
    bot = VkBot(assistant.settings, dialogue_answer_fn=lambda q, h: {"answer": "ответ"})
    bot.sleep = bot.typing = Mock()
    bot.api = Mock(side_effect=VkApiError(10, "temporary"))
    bot.handle_message({"peer_id": 7, "text": Q})
    assert bot.api.call_count == 3
    assert bot.stats["answers"] == 0 and bot.stats["send_failed"] == 1
    assert not bot.memory.get(7)


def test_reset_does_not_reuse_contextual_answer(fake_ollama):
    bot = VkBot(assistant.settings)
    bot.typing = bot.send = Mock()
    bot.memory.add_exchange(10, "Вопрос", "Ответ")
    for question in (Q, "сброс", Q, Q):
        bot.handle_message({"peer_id": 10, "text": question})
    assert len(fake_ollama.answer_calls) == 2
    assert bot.stats["cached"] == 1


def test_smoke_is_separate_and_reproducible(tmp_path, fake_ollama):
    from scripts import run_benchmark as bench
    source = bench.ROOT / "benchmark" / "scenarios.csv"
    csv_path, json_path, meta = bench.run(source, tmp_path, answer_fn=assistant.answer, smoke=True, progress=True)
    assert csv_path.parent == tmp_path / "smoke"
    assert csv_path.is_file() and json_path.is_file()
    assert meta["scenarios_count"] == 12 and meta["smoke"]
    assert meta["kb_unchanged"] and meta["scenarios_unchanged"]
    assert meta["run_started_at"] <= meta["run_finished_at"]
    assert meta["max_chunks_per_doc"] == assistant.settings.max_chunks_per_doc


def test_doctor_rejects_false_refusal(monkeypatch):
    from scripts import doctor
    monkeypatch.setattr(doctor, "_failed", False)
    monkeypatch.setattr(assistant, "answer", lambda q: {"refused": True, "answer": "Нет данных."})
    doctor.check_answer()
    assert doctor._failed


def test_failure_with_manual_labels_excluded_from_quality(tmp_path, capsys):
    from scripts import calc_metrics
    path = tmp_path / "results.csv"
    path.write_text("id,in_kb,expected_chunk_ids,retrieved_chunk_ids,refused,correct,bot_answer\n"
                    "a,yes,x,x,false,yes,ok\nb,yes,y,,,no,error\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps({"questions": [{"id": "b", "error": "fail"}]}))
    assert calc_metrics.main([str(path)]) == 0
    line = next(x for x in capsys.readouterr().out.splitlines() if "correct (in_kb=yes)" in x)
    assert "1.0000 (1/1)" in line


def test_release_check_stops_before_models_if_validation_fails(monkeypatch):
    from scripts import release_check
    run = Mock(return_value=Mock(returncode=1))
    monkeypatch.setattr(release_check.subprocess, "run", run)
    assert release_check.main(["--smoke"]) == 1
    run.assert_called_once()


def test_full_check_calculates_its_own_result_without_vk(monkeypatch, tmp_path):
    from scripts import release_check, run_benchmark, calc_metrics
    steps = Mock(return_value=Mock(returncode=0))
    monkeypatch.setattr(release_check.subprocess, "run", steps)
    path = tmp_path / "results_2.csv"
    meta = dict(kb_unchanged=True, scenarios_unchanged=True, kb_version_from_answer=["v0.2"],
                kb_version="v0.2", errors_count=0)
    monkeypatch.setattr(run_benchmark, "run", Mock(return_value=(path, path.with_suffix(".json"), meta)))
    from scripts import review
    monkeypatch.setattr(review, "save", Mock())
    metrics = Mock(return_value=0)
    monkeypatch.setattr(calc_metrics, "main", metrics)
    assert release_check.main(["--full"]) == 0
    assert "--no-vk" in steps.call_args.args[0]
    metrics.assert_called_once_with([str(path)])
    review.save.assert_called_once_with(path)
