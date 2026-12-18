"""Оценки ответов 👍/👎 и их учёт при следующих ответах.

Оценки из ВК пишутся в logs/feedback.jsonl (одна строка JSON на оценку) и при старте бота
читаются обратно, поэтому учёт переживает перезапуск.

Как оценки влияют на ответы (только бот, benchmark через answer() их не видит):

* 👎 «Не помогло» - ответ на этот вопрос убирается из кэша. Пока у вопроса дизлайков больше,
  чем лайков, бот генерирует ответ заново: берёт на 3 фрагмента больше и сообщает модели,
  какой ответ уже не помог, чтобы она проверила фрагменты внимательнее и не повторила его.
* 👍 «Помогло» - ответ закрепляется: хранится в logs/approved_answers.jsonl и выдаётся сразу,
  в том числе после перезапуска, пока не сменилась база или модель. Под ним бот пишет,
  скольким людям ответ уже помог.

Голос считается один раз от одного человека на один вопрос (последняя оценка заменяет
прежнюю), поэтому накрутить рейтинг одного ответа многократным нажатием нельзя.
"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger("feedback")

_WORDS_RE = re.compile(r"[a-zа-яё0-9]+")


def question_key(question: str) -> str:
    """Нормализованный вопрос: регистр, ё/е и знаки препинания не влияют."""
    return " ".join(_WORDS_RE.findall((question or "").lower().replace("ё", "е")))


@dataclass
class QuestionStats:
    votes: dict[str, str] = field(default_factory=dict)  # peer_id -> "up" | "down"
    bad_answers: list[str] = field(default_factory=list)  # последние ответы с 👎

    @property
    def up(self) -> int:
        return sum(1 for v in self.votes.values() if v == "up")

    @property
    def down(self) -> int:
        return sum(1 for v in self.votes.values() if v == "down")

    @property
    def disliked(self) -> bool:
        return self.down > self.up

    @property
    def liked(self) -> bool:
        return self.up > 0 and self.up > self.down


class FeedbackStore:
    """Потокобезопасный учёт оценок с сохранением в JSONL."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.path = self.log_dir / "feedback.jsonl"
        self.approved_path = self.log_dir / "approved_answers.jsonl"
        self._lock = threading.Lock()
        self._stats: dict[str, QuestionStats] = {}
        self._approved: dict[tuple[str, str], dict[str, Any]] = {}
        self._load()

    # ---------- загрузка ----------
    def _load(self) -> None:
        for rec in _read_jsonl(self.path):
            # Старые записи не разделяли диалоговые и самостоятельные ответы.
            if rec.get("scope") != "standalone":
                continue
            if rec.get("question") and rec.get("rating") in ("up", "down"):
                self._apply(rec["question"], rec.get("answer") or "", rec["rating"], str(rec.get("peer_id")))
        for rec in _read_jsonl(self.approved_path):
            key = (rec.get("key") or "", rec.get("version") or "")
            if key[0] and isinstance(rec.get("result"), dict):
                if rec.get("revoked"):
                    self._approved.pop(key, None)
                else:
                    self._approved[key] = rec["result"]

    def _apply(self, question: str, answer: str, rating: str, peer: str) -> QuestionStats:
        st = self._stats.setdefault(question_key(question), QuestionStats())
        st.votes[peer] = rating
        if rating == "down" and answer and answer not in st.bad_answers:
            st.bad_answers = (st.bad_answers + [answer])[-3:]
        return st

    # ---------- запись ----------
    def record(self, *, peer_id: int, rating: str, question: str | None, answer: str | None,
               answer_id: str | None = None, contextual: bool = False) -> QuestionStats | None:
        rec = {
            "scope": "dialogue" if contextual else "standalone",
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "peer_id": peer_id,
            "rating": "up" if rating == "up" else "down",
            "answer_id": answer_id,
            "question": question,
            "answer": answer,
        }
        with self._lock:
            _append_jsonl(self.path, rec)
            if contextual or not question:
                return None
            return self._apply(question, answer or "", rec["rating"], str(peer_id))

    def stats(self, question: str) -> QuestionStats | None:
        with self._lock:
            st = self._stats.get(question_key(question))
            if st is None:
                return None
            return QuestionStats(dict(st.votes), list(st.bad_answers))

    # ---------- закреплённые ответы ----------
    def approve(self, question: str, version: str, result: dict[str, Any]) -> None:
        key = (question_key(question), version)
        clean = {k: v for k, v in result.items() if k not in ("latency_ms", "cached", "helpful_votes")}
        with self._lock:
            self._approved[key] = clean
            _append_jsonl(self.approved_path, {"key": key[0], "version": version, "result": clean})

    def revoke(self, question: str, version: str) -> None:
        key = (question_key(question), version)
        with self._lock:
            if self._approved.pop(key, None) is not None:
                _append_jsonl(self.approved_path, {"key": key[0], "version": version, "result": {}, "revoked": True})

    def approved(self, question: str, version: str) -> dict[str, Any] | None:
        with self._lock:
            res = self._approved.get((question_key(question), version))
            return dict(res) if res else None

    # ---------- сводка ----------
    def summary(self, top: int = 5) -> dict[str, Any]:
        with self._lock:
            items = list(self._stats.items())
        up = sum(s.up for _, s in items)
        down = sum(s.down for _, s in items)
        worst = sorted((s for s in items if s[1].down), key=lambda x: (x[1].up - x[1].down, -x[1].down))[:top]
        best = sorted((s for s in items if s[1].up), key=lambda x: (x[1].down - x[1].up, -x[1].up))[:top]
        return {
            "questions": len(items),
            "up": up,
            "down": down,
            "worst": [(k, s.up, s.down) for k, s in worst],
            "best": [(k, s.up, s.down) for k, s in best],
        }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # битая строка (например, при аварийном выключении) не ломает загрузку
            if isinstance(rec, dict):
                out.append(rec)
    return out


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        log.exception("Не удалось записать %s", path.name)


_store: FeedbackStore | None = None
_store_lock = threading.Lock()


def get_store(log_dir: Path | None = None) -> FeedbackStore:
    """Общий экземпляр для бота (создаётся при первом обращении)."""
    global _store
    with _store_lock:
        if _store is None or (log_dir is not None and _store.log_dir != Path(log_dir)):
            from src.config import settings

            _store = FeedbackStore(Path(log_dir) if log_dir is not None else settings.log_dir)
        return _store


def reset_store() -> None:
    global _store
    with _store_lock:
        _store = None
