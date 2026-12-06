"""Тесты каркаса бота без интернета: ВК API подменяется заглушкой."""
from __future__ import annotations

from typing import Any

from src.assistant import answer
from src.config import settings
from src.vk_bot import VkBot, format_reply, split_message

CONTRACT_KEYS = {"answer", "refused", "sources", "retrieved", "context_chunk_ids", "error", "kb_version", "latency_ms"}


def test_answer_contract_fields():
    for q in ["Как получить справку?", "", "привет", "x" * 5000]:
        res = answer(q)
        assert set(res) == CONTRACT_KEYS, q
        assert isinstance(res["answer"], str) and res["answer"]
        assert isinstance(res["refused"], bool)
        assert isinstance(res["latency_ms"], int)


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
