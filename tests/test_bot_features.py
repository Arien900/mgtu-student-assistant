"""Новые функции VK-бота: меню тем, ссылка на источник, голосовые, /stats для админов."""
from __future__ import annotations

import dataclasses
import json

import src.assistant
from src import feedback
from src.vk_bot import TOPICS, VkBot, feedback_keyboard, topics_keyboard, voice_transcript

INLINE = {"keyboard": True, "inline_keyboard": True}


class Recorder:
    def __init__(self, answer=None):
        self.sent: list[tuple[int, str, str | None]] = []
        self.asked: list[str] = []
        self._answer = answer or {"answer": "Ответ", "sources": [{"title": "T", "url": "https://magtu.ru/x"}],
                                  "retrieved": [{"chunk_id": "a", "rank": 1, "score": 0.9}], "error": None,
                                  "latency_ms": 1200, "refused": False}

    def bot(self, cfg=None) -> VkBot:
        cfg = cfg or src.assistant.settings

        def ans(question, history):
            self.asked.append(question)
            return dict(self._answer)

        b = VkBot(cfg, answer_fn=lambda q: {}, dialogue_answer_fn=ans)
        b.typing = lambda peer_id: None
        b.send = lambda peer, text, *, http=None, keyboard=None: self.sent.append((peer, text, keyboard))
        return b


def _msg(text="", client=INLINE, **extra):
    return {"peer_id": 10, "from_id": 10, "text": text, "_client_info": client, **extra}


def test_topics_menu_fits_vk_limits():
    kb = json.loads(topics_keyboard())
    buttons = [b for row in kb["buttons"] for b in row]
    assert kb["inline"] and len(buttons) == len(TOPICS) <= 10 and len(kb["buttons"]) <= 6
    for _, questions in TOPICS.values():
        assert all(len(q) <= 40 for q in questions)  # лимит подписи кнопки ВК


def test_topics_command_and_topic_button():
    r = Recorder()
    bot = r.bot()
    bot.handle_message(_msg("Темы"))
    assert "тему" in r.sent[-1][1] and json.loads(r.sent[-1][2])["inline"]
    bot.handle_message(_msg("📚 Темы", payload=json.dumps({"topic": "stipend"})))
    labels = [b["action"]["label"] for row in json.loads(r.sent[-1][2])["buttons"] for b in row]
    assert "Какие есть стипендии?" in labels
    assert r.asked == []  # меню не тратит время модели


def test_topics_without_inline_keyboard_lists_text():
    r = Recorder()
    r.bot().handle_message(_msg("что ты знаешь", client={}))
    assert "Стипендии" in r.sent[-1][1]


def test_answer_has_source_button_and_feedback():
    r = Recorder()
    r.bot().handle_message(_msg("Как получить справку?"))
    rows = json.loads(r.sent[-1][2])["buttons"]
    assert rows[0][0]["action"]["payload"]
    link = rows[1][0]["action"]
    assert link["type"] == "open_link" and link["link"] == "https://magtu.ru/x"


def test_feedback_keyboard_without_url_has_no_link_row():
    assert len(json.loads(feedback_keyboard("abc"))["buttons"]) == 1
    assert len(json.loads(feedback_keyboard("abc", "javascript:alert(1)"))["buttons"]) == 1


def test_voice_message_with_transcript_is_answered():
    r = Recorder()
    voice = {"type": "audio_message", "audio_message": {"transcript": "скока платят стипуху"}}
    r.bot().handle_message(_msg("", attachments=[voice]))
    assert r.asked == ["скока платят стипуху"]
    assert "Услышал" in r.sent[-1][1] and "Ответ" in r.sent[-1][1]


def test_voice_without_transcript_asks_for_text():
    r = Recorder()
    r.bot().handle_message(_msg("", attachments=[{"type": "audio_message", "audio_message": {}}]))
    assert r.asked == [] and "текстом" in r.sent[-1][1]
    assert voice_transcript({"attachments": [{"type": "photo"}]}) is None


def test_stats_only_for_admins():
    r = Recorder()
    cfg = dataclasses.replace(src.assistant.settings, admin_ids=frozenset({10}))
    bot = r.bot(cfg)
    bot.handle_message(_msg("Как получить справку?"))
    feedback.get_store(cfg.log_dir).record(peer_id=5, rating="down", question="где столовая", answer="x")
    bot.handle_message(_msg("/stats"))
    text = r.sent[-1][1]
    assert "ответов: 1" in text and "1.2 с" in text and "где столовая" in text

    r2 = Recorder()
    r2.bot().handle_message(_msg("/stats"))  # не админ: обычный вопрос к базе
    assert r2.asked == ["/stats"]
