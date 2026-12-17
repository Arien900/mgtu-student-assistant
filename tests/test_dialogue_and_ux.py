"""Память диалога, команды бота, клавиатуры и оценки ответов (ВК подменён)."""
from __future__ import annotations

import json

import src.assistant
from src.dialogue import DialogueMemory
from src.messages import msg
from src.vk_bot import MAIN_KEYBOARD, VkApiError, VkBot
from tests.test_bot import FakeResp, FakeSession


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# ---------- DialogueMemory ----------

def test_memory_keeps_last_exchanges_per_peer():
    mem = DialogueMemory(max_messages=4)
    for i in range(3):
        mem.add_exchange(1, f"вопрос {i}", f"ответ {i}")
    hist = mem.get(1)
    assert [m["content"] for m in hist] == ["вопрос 1", "ответ 1", "вопрос 2", "ответ 2"]
    assert mem.get(2) == []


def test_memory_forgets_after_ttl():
    clock = Clock()
    mem = DialogueMemory(ttl_s=60, clock=clock)
    mem.add_exchange(1, "где деканат?", "в корпусе 1")
    clock.now += 59
    assert mem.get(1)
    clock.now += 2
    assert mem.get(1) == [] and len(mem) == 0


def test_memory_limits_number_of_peers():
    mem = DialogueMemory(max_peers=2)
    for peer in (1, 2, 3):
        mem.add_exchange(peer, "q", "a")
    assert mem.get(1) == [] and mem.get(2) and mem.get(3)


def test_memory_reset_and_truncation():
    mem = DialogueMemory()
    mem.add_exchange(1, "x" * 5000, "y")
    assert len(mem.get(1)[0]["content"]) == 1500
    mem.reset(1)
    assert mem.get(1) == []


# ---------- команды и клавиатуры ----------

def _bot(answer_text="Ответ по базе.", retrieved=True, error=None):
    s = FakeSession([])
    calls = []

    def dialogue(question, history):
        calls.append((question, history))
        return {
            "answer": answer_text,
            "sources": [],
            "retrieved": [{"chunk_id": "c1", "score": 0.7, "rank": 1}] if retrieved else [],
            "error": error,
        }

    bot = VkBot(src.assistant.settings, answer_fn=lambda q: {}, dialogue_answer_fn=dialogue, session=s)
    return bot, s, calls


FULL_CLIENT = {"keyboard": True, "inline_keyboard": True}


def test_reset_command_clears_history_and_shows_keyboard():
    bot, s, calls = _bot()
    bot.handle_message({"peer_id": 5, "text": "Где деканат?"})
    bot.handle_message({"peer_id": 5, "text": "Сбросить диалог", "_client_info": FULL_CLIENT})
    bot.handle_message({"peer_id": 5, "text": "А когда он работает?"})
    assert s.sent[1]["message"] == msg("reset") and s.sent[1]["keyboard"] == MAIN_KEYBOARD
    assert calls[1] == ("А когда он работает?", [])  # история забыта
    assert len(calls) == 2  # команда не ушла в RAG


def test_help_command_not_sent_to_rag():
    bot, s, calls = _bot()
    for text in ("Помощь", "/help", "что ты умеешь?"):
        bot.handle_message({"peer_id": 5, "text": text})
    assert calls == [] and all(d["message"] == msg("help") for d in s.sent)


def test_feedback_buttons_under_rag_answer_and_logged(isolated_log_dir):
    bot, s, _ = _bot()
    bot.handle_message({"peer_id": 5, "text": "Как получить справку?", "_client_info": FULL_CLIENT})
    kb = json.loads(s.sent[0]["keyboard"])
    assert kb["inline"] is True
    up = kb["buttons"][0][0]["action"]
    bot.handle_message({"peer_id": 5, "text": up["label"], "payload": up["payload"], "_client_info": FULL_CLIENT})
    assert s.sent[1]["message"] == msg("feedback_thanks")
    record = json.loads((isolated_log_dir / "feedback.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["rating"] == "up" and record["question"] == "Как получить справку?"
    assert "Ответ по базе." in record["answer"]


def test_no_keyboards_for_old_clients_and_service_or_error_answers():
    bot, s, _ = _bot()
    bot.handle_message({"peer_id": 5, "text": "Как получить справку?"})  # клиент без клавиатур
    assert "keyboard" not in s.sent[0]
    bot, s, _ = _bot(retrieved=False)
    bot.handle_message({"peer_id": 5, "text": "", "_client_info": FULL_CLIENT, "attachments": [{}]})
    assert "keyboard" not in s.sent[0]
    bot, s, _ = _bot(error="LLMTimeout")
    bot.handle_message({"peer_id": 5, "text": "Как получить справку?", "_client_info": FULL_CLIENT})
    assert "keyboard" not in s.sent[0]  # при сбое не просим оценку


def test_greeting_gets_main_keyboard():
    bot, s, _ = _bot(answer_text=msg("greeting"), retrieved=False)
    bot.handle_message({"peer_id": 5, "text": "Начать", "_client_info": FULL_CLIENT})
    assert s.sent[0]["keyboard"] == MAIN_KEYBOARD


def test_keyboard_rejected_by_vk_falls_back_to_plain_text():
    bot, s, _ = _bot()
    original_post = s.post

    def post(url, data=None, timeout=None):
        if url.endswith("messages.send") and "keyboard" in data:
            return FakeResp({"error": {"error_code": 912, "error_msg": "This is a chat bot feature"}})
        return original_post(url, data=data, timeout=timeout)

    s.post = post
    bot.handle_message({"peer_id": 5, "text": "Помощь", "_client_info": FULL_CLIENT})
    assert len(s.sent) == 1 and "keyboard" not in s.sent[0]
    assert bot.keyboards_enabled is False


def test_other_vk_errors_on_send_are_not_swallowed():
    bot, s, _ = _bot()
    s.post = lambda url, data=None, timeout=None: FakeResp({"error": {"error_code": 901, "error_msg": "no access"}})
    try:
        bot.send(5, "текст", keyboard=MAIN_KEYBOARD)
    except VkApiError as exc:
        assert exc.code == 901
    else:
        raise AssertionError("ошибка 901 должна пробрасываться")


def test_client_info_passed_from_longpoll_event():
    bot, s, _ = _bot()
    event = {"type": "message_new", "object": {"message": {"peer_id": 5, "text": "Помощь"}, "client_info": FULL_CLIENT}}
    bot.process_updates([event])
    bot.pool.shutdown(wait=True)
    assert s.sent[0]["keyboard"] == MAIN_KEYBOARD


# ---------- кэш ответов бота ----------

def test_dialogue_cache_reuses_standalone_answer(fake_ollama):
    from src import assistant
    assistant.clear_cache()
    first = assistant.answer_dialogue("Как получить справку об обучении?", [])
    calls = len(fake_ollama.answer_calls)
    second = assistant.answer_dialogue("как получить справку об обучении", [])
    assert len(fake_ollama.answer_calls) == calls  # модель повторно не вызывалась
    assert second["answer"] == first["answer"] and second["sources"] == first["sources"]


def test_benchmark_answer_never_uses_cache(fake_ollama):
    from src import assistant
    assistant.clear_cache()
    assistant.answer_dialogue("Как получить справку об обучении?", [])
    calls = len(fake_ollama.answer_calls)
    assistant.answer("Как получить справку об обучении?")
    assert len(fake_ollama.answer_calls) == calls + 1


def test_cache_skips_errors_and_changes_with_kb(fake_ollama, monkeypatch):
    from src import assistant, retriever
    assistant.clear_cache()
    assistant._cache_put("вопрос", {"answer": "x", "error": "LLMTimeout", "retrieved": [{}]})
    assert assistant._cache_get("вопрос") is None
    assistant._cache_put("вопрос", {"answer": "x", "error": None, "retrieved": [{}]})
    assert assistant._cache_get("вопрос")["answer"] == "x"
    monkeypatch.setattr(retriever, "current_kb_hash", lambda: "other")
    assert assistant._cache_get("вопрос") is None  # база изменилась


def test_flood_from_one_user_is_limited_but_others_served():
    import threading
    gate = threading.Event()
    s = FakeSession([])

    def slow(question, history):
        gate.wait(5)
        return {"answer": "ok", "sources": [], "retrieved": [], "error": None}

    bot = VkBot(src.assistant.settings, answer_fn=lambda q: {}, dialogue_answer_fn=slow, session=s)
    bot.typing = lambda peer_id: None
    ev = lambda peer, text: {"type": "message_new", "object": {"message": {"peer_id": peer, "text": text}}}
    bot.process_updates([ev(1, f"вопрос {i}") for i in range(5)] + [ev(2, "мой вопрос")])
    gate.set()
    bot.pool.shutdown(wait=True)
    texts = [d["message"] for d in s.sent]
    assert texts.count(msg("slow_down")) == 2      # 4-й и 5-й вопрос от peer 1
    assert texts.count("ok") == 4                  # 3 от peer 1 + 1 от peer 2
    assert bot._pending == 0 and bot._pending_by_peer == {}


def test_console_chat_remembers_and_resets(monkeypatch, capsys):
    from src import console_chat
    seen = []

    def fake_dialogue(q, history):
        seen.append((q, list(history)))
        return {"answer": f"ответ: {q}", "sources": [], "latency_ms": 1}

    monkeypatch.setattr(console_chat, "answer_dialogue", fake_dialogue)
    inputs = iter(["Где деканат?", "а когда работает?", "сброс", "а где это?", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    assert console_chat.main() == 0
    assert seen[1][1][0]["content"] == "Где деканат?"
    assert seen[2] == ("а где это?", [])
    assert msg("reset") in capsys.readouterr().out
