"""Тесты каркаса бота без интернета: ВК API подменяется заглушкой."""
from __future__ import annotations

from typing import Any

from src.assistant import answer
from src.config import settings
from src.vk_bot import VkBot, format_reply, split_message

CONTRACT_KEYS = {
    "answer", "refused", "sources", "retrieved", "context_chunk_ids", "error", "kb_version", "latency_ms",
    # добавлены по п. 7 контракта (docs/03_architecture.md)
    "llm_model", "embedding_model", "top_k", "relevance_threshold",
}


def test_answer_contract_fields():
    for q in ["Как получить справку?", "", "привет", "x" * 5000]:
        res = answer(q)
        assert set(res) == CONTRACT_KEYS, q
        assert isinstance(res["answer"], str) and res["answer"]
        assert isinstance(res["refused"], bool)
        assert isinstance(res["latency_ms"], int)
        assert isinstance(res["top_k"], int) and isinstance(res["relevance_threshold"], float)
        assert isinstance(res["llm_model"], str) and isinstance(res["embedding_model"], str)


def test_split_message():
    text = ("абзац " * 900).strip()  # ~5400 символов
    parts = split_message(text)
    assert len(parts) == 2 and all(len(p) <= 4000 for p in parts)
    assert " ".join(parts).split() == text.split()
    assert split_message("") == []


def test_format_reply_with_sources():
    out = format_reply({"answer": "Ответ.", "sources": [{"title": "Положение", "url": "https://x", "chunk_id": "a"}]})
    assert "Ответ." in out and "Положение https://x" in out


class FakeResp:
    def __init__(self, data: Any):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class FakeSession:
    """Имитирует api.vk.com и long poll сервер."""

    def __init__(self, poll_responses):
        self.poll_responses = list(poll_responses)
        self.sent: list[dict] = []
        self.calls: list[str] = []

    def post(self, url, data=None, timeout=None):
        method = url.rsplit("/", 1)[-1]
        self.calls.append(method)
        if method == "groups.getLongPollServer":
            return FakeResp({"response": {"server": "https://lp.vk.test", "key": "K", "ts": "10"}})
        if method == "messages.send":
            self.sent.append(data)
            return FakeResp({"response": 1})
        return FakeResp({"response": 1})

    def get(self, url, params=None, timeout=None):
        return FakeResp(self.poll_responses.pop(0))


def _bot(session):
    bot = VkBot(settings, session=session)
    return bot


def test_longpoll_message_flow():
    msg_event = {"type": "message_new", "object": {"message": {"peer_id": 42, "from_id": 42, "text": "привет"}}}
    s = FakeSession([{"ts": "11", "updates": [msg_event]}])
    bot = _bot(s)
    bot.refresh_server()
    bot.poll_once()
    bot.pool.shutdown(wait=True)
    assert bot.ts == "11"
    assert len(s.sent) == 1 and s.sent[0]["peer_id"] == 42
    assert "Магни" in s.sent[0]["message"]


def test_longpoll_failed_codes():
    s = FakeSession([{"failed": 1, "ts": "50"}, {"failed": 2}, {"failed": 3}])
    bot = _bot(s)
    bot.refresh_server()
    bot.poll_once()
    assert bot.ts == "50"
    bot.poll_once()  # новый key, ts сохраняется
    assert bot.ts == "50" and s.calls.count("groups.getLongPollServer") == 2
    bot.poll_once()  # всё заново
    assert bot.ts == "10"


def test_answer_crash_gives_error_message():
    s = FakeSession([])
    bot = VkBot(settings, answer_fn=lambda q: 1 / 0, session=s)
    bot.handle_message({"peer_id": 7, "text": "вопрос"})
    assert len(s.sent) == 1 and "неполадки" in s.sent[0]["message"]


def test_attachment_without_text():
    s = FakeSession([])
    bot = _bot(s)
    bot.handle_message({"peer_id": 7, "text": "", "attachments": [{"type": "photo"}]})
    assert "только текст" in s.sent[0]["message"]


def test_long_answer_is_split():
    s = FakeSession([])
    bot = VkBot(settings, answer_fn=lambda q: {"answer": "слово " * 1500, "sources": []}, session=s)
    bot.handle_message({"peer_id": 7, "text": "вопрос"})
    assert len(s.sent) == 3


# ---------- Замечания ревью PR #1 ----------

class BrokenJsonResp(FakeResp):
    def json(self):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")


def test_answer_log_goes_to_tmp(isolated_log_dir):
    answer("привет")
    log_file = isolated_log_dir / "answers.jsonl"
    assert log_file.exists() and "привет" in log_file.read_text(encoding="utf-8")


class ScriptedPollSession(FakeSession):
    """Long Poll отдаёт заранее заданные объекты ответа (в т.ч. битые)."""

    def get(self, url, params=None, timeout=None):
        return self.poll_responses.pop(0)


def test_run_survives_broken_json():
    msg_event = {"type": "message_new", "object": {"message": {"peer_id": 5, "text": "привет"}}}
    s = ScriptedPollSession([
        BrokenJsonResp(None),                         # сервер вернул не JSON
        FakeResp(["не", "словарь"]),                  # JSON, но неожиданного вида
        FakeResp({"ts": "12", "updates": [msg_event]}),
    ])
    bot = _bot(s)
    bot.sleep = lambda sec: None
    bot.run(should_stop=lambda: not s.poll_responses)
    bot.pool.shutdown(wait=True)
    assert bot.ts == "12"
    assert len(s.sent) == 1 and "Магни" in s.sent[0]["message"]


def test_run_retries_temporary_vk_error_but_stops_on_bad_token():
    from src.vk_bot import VkApiError

    bot = _bot(FakeSession([]))
    bot.sleep = lambda sec: None
    errors = [VkApiError(10, "Internal server error"), VkApiError(5, "User authorization failed")]

    def poll():
        raise errors.pop(0)

    bot.poll_once = poll
    try:
        bot.run()
    except VkApiError as exc:
        assert exc.code == 5
    else:
        raise AssertionError("ошибка токена должна останавливать бота")
    assert not errors  # временную ошибку 10 бот пережил и опросил ещё раз


def test_separate_sessions_by_default():
    bot = VkBot(settings)
    assert bot.poll_http is not bot.send_http
    bot.pool.shutdown()


def test_typing_kept_alive_during_long_answer():
    import time

    s = FakeSession([])

    def slow_answer(q):
        time.sleep(0.35)
        return {"answer": "готово", "sources": []}

    bot = VkBot(settings, answer_fn=slow_answer, session=s)
    bot.typing_interval = 0.1
    bot.handle_message({"peer_id": 7, "text": "вопрос"})
    assert s.calls.count("messages.setActivity") >= 3  # первый + продления
    assert s.calls[-1] == "messages.send"  # после отправки «печатает» больше не шлём


def test_queue_notice_and_limit():
    import threading

    s = FakeSession([])
    release = threading.Event()
    bot = VkBot(settings, answer_fn=lambda q: release.wait(5) and {"answer": "ок", "sources": []}, session=s)
    bot.max_queue = 2

    def event(peer):
        return {"type": "message_new", "object": {"message": {"peer_id": peer, "text": "вопрос"}}}

    bot.process_updates([event(1), event(2), event(3)])
    texts = {d["peer_id"]: d["message"] for d in s.sent}
    assert 1 not in texts                      # первый сразу в работе, без уведомления
    assert "2-й в очереди" in texts[2]         # второй узнаёт, что ждёт
    assert "через пару минут" in texts[3]      # третий не влез в очередь
    release.set()
    bot.pool.shutdown(wait=True)
    assert bot._pending == 0


def test_vk_bot_passes_separate_dialogue_history_per_peer():
    s = FakeSession([])
    received = []

    def dialogue_answer(question, history):
        received.append((question, list(history)))
        return {"answer": f"ответ на: {question}", "sources": []}

    bot = VkBot(
        settings,
        answer_fn=lambda q: {"answer": q, "sources": []},
        dialogue_answer_fn=dialogue_answer,
        session=s,
    )
    bot.handle_message({"peer_id": 10, "text": "Где находится деканат?"})
    bot.handle_message({"peer_id": 10, "text": "А когда он работает?"})
    bot.handle_message({"peer_id": 20, "text": "А где столовая?"})

    assert received[0] == ("Где находится деканат?", [])
    assert received[1][0] == "А когда он работает?"
    assert received[1][1][0] == {"role": "user", "content": "Где находится деканат?"}
    assert received[1][1][1]["role"] == "assistant"
    assert received[2] == ("А где столовая?", [])
    bot.pool.shutdown(wait=True)
