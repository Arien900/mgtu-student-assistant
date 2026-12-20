"""Поиск по базе знаний: эмбеддинги bge-m3 через Ollama и косинусная близость.

Индекс строится по data/processed/chunks.jsonl и кэшируется в data/index/ (каталог в .gitignore).
Имя файла кэша содержит модель эмбеддингов и SHA-256 файла базы, поэтому при любой правке базы
индекс пересчитывается сам.

**Единицы score.** Косинусная близость плюс поправка на редкие слова,
ограниченная диапазоном 0..1. В этих же единицах
задаётся RELEVANCE_THRESHOLD в .env.

Перестроить индекс вручную (например, после обновления базы на машине бота):

    python -m src.retriever --build
    python -m src.retriever "скока преподов в унике воркает"   # посмотреть top-k
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from src.config import ROOT_DIR, Settings, settings
from src.query import Vocabulary, staff_listing, subject

CHUNKS_FILE = ROOT_DIR / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = ROOT_DIR / "data" / "index"
EMBED_BATCH = 16


class RetrievalError(RuntimeError):
    """Поиск недоступен: нет базы, Ollama не отвечает, нет модели эмбеддингов."""


# ---------- Нормализация разговорных запросов ----------
# Студенты пишут «скока преподов в унике», а в базе «преподаватели университета».
# bge-m3 часть сленга понимает и сама, но явная замена делает поиск устойчивее и дешевле,
# чем переписывать вопрос моделью. Ключ - начало слова (регистр не важен).
# Встроенный минимум; полный словарь (сотни слов) лежит в data/slang.csv и дополняет его.
SLANG: dict[str, str] = {
    "скока": "сколько",
    "скоко": "сколько",
    "чо": "что",
    "че": "что",
    "чё": "что",
    "шо": "что",
    "щас": "сейчас",
    "ща": "сейчас",
    "препод": "преподаватель",
    "преп": "преподаватель",
    "уник": "университет",
    "универ": "университет",
    "вуз": "университет",
    "магу": "МГТУ",
    "магниту": "МГТУ",
    "общаг": "общежитие",
    "общажн": "общежитие",
    "стипух": "стипендия",
    "стипа": "стипендия",
    "степух": "стипендия",
    "стипендос": "стипендия",
    "зачетк": "зачётная книжка",
    "зачётк": "зачётная книжка",
    "студак": "студенческий билет",
    "студик": "студенческий билет",
    "пар": "занятия расписание",
    "расп": "расписание",
    "физра": "физическая культура",
    "физр": "физическая культура",
    "воркает": "работает",
    "воркают": "работают",
    "ворк": "работа",
    "сесся": "сессия",
    "сесс": "сессия",
    "хвост": "академическая задолженность",
    "долг": "академическая задолженность",
    "деки": "деканат",
    "лк": "личный кабинет",
    "лкс": "личный кабинет студента",
    "инфа": "информация",
    "инфу": "информация",
    "доки": "документы",
    "каб": "кабинет аудитория",
    "ауд": "аудитория",
    "практос": "практика",
    "диплом": "диплом выпускная квалификационная работа",
    "вкр": "выпускная квалификационная работа",
    "курсач": "курсовая работа",
    "курсов": "курсовая работа",
    "бюджет": "бюджетное место",
    "платк": "платное обучение",
    "отчисл": "отчисление",
    "академ": "академический отпуск",
}
SLANG_FILE = Path(__file__).resolve().parents[1] / "data" / "slang.csv"
SLANG_EXACT: dict[str, str] = {"уму": "учебно-методическое управление"}
SLANG_PHRASES: dict[str, str] = {}


def _load_slang_file(path: Path = SLANG_FILE) -> int:
    """Подгрузить data/slang.csv: key,normal,match(prefix|exact),category. Возвращает число записей."""
    import csv

    if not path.exists():
        return 0
    n = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row.get("key") or "").strip().lower()
            norm = (row.get("normal") or "").strip()
            if not key or not norm:
                continue
            if " " in key:
                SLANG_PHRASES[key] = norm
            elif (row.get("match") or "prefix").strip() == "exact":
                SLANG_EXACT[key] = norm
            else:
                SLANG.setdefault(key, norm)
            n += 1
    return n


SLANG_FILE_ENTRIES = _load_slang_file()
_SLANG_PREFIXES = sorted(SLANG, key=len, reverse=True)
# Однословные запросы слишком неоднозначны для обычного embedding-поиска.
# Добавляем тематические термины для retrieval, но сам ответ не генерируем:
# assistant.py попросит пользователя уточнить намерение.
SHORT_QUERY_EXPANSIONS = {
    "портал": "образовательный портал каталог ресурсов адрес newlms доступ восстановление доступа личный кабинет",
    "перевод": "переход с платного обучения на бюджет перевод с платного обучения внутренний перевод на другую специальность заявление",
}
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9-]+")
# Слова, которые нельзя трактовать как сленг, хотя они начинаются похоже.
_SLANG_STOP = {"академия", "академии", "академию", "академией", "парк", "парковка", "парадный", "прав", "праве", "права", "правила", "правило", "долго", "долгий"}


# Падежные окончания: короткий ключ («пар», «уник») совпадает только с ними, иначе «пар»
# поймал бы «пароль», а «уник» - «уникальный».
_ENDINGS = {"", "а", "у", "ы", "е", "и", "я", "ю", "ь", "ой", "ей", "ом", "ем", "ов", "ев",
            "ам", "ям", "ами", "ями", "ах", "ях", "ке", "ку", "ка", "ки"}


def _slang_match(word: str, key: str) -> bool:
    if not word.startswith(key):
        return False
    rest = word[len(key):]
    if len(key) < 5:
        return rest in _ENDINGS
    return len(rest) <= 4


def normalize_query(text: str) -> str:
    """Вернуть запрос, в котором разговорные слова дополнены нормальными формами.

    Исходные слова сохраняются (база может содержать и их), нормальная форма добавляется
    рядом: «скока преподов» -> «скока сколько преподов преподаватель».
    """
    words = _WORD_RE.findall(text)
    out: list[str] = []
    for word in words:
        out.append(word)
        low = word.lower()
        if low in _SLANG_STOP:
            continue
        exact = SLANG_EXACT.get(low)
        if exact is not None:
            if exact.lower() != low:
                out.append(exact)
            continue
        for prefix in _SLANG_PREFIXES:
            if _slang_match(low, prefix):
                norm = SLANG[prefix]
                if norm.lower() != low:
                    out.append(norm)
                break
    low_text = " ".join(w.lower() for w in words)
    for phrase, norm in SLANG_PHRASES.items():
        if f" {phrase} " in f" {low_text} " and norm.lower() not in low_text:
            out.append(norm)
    normalized = " ".join(out)
    if re.search(r"\bбиблиотек\w*", low_text) and re.search(r"\b(?:аудитор|адрес|кабинет|корпус)\w*", low_text):
        normalized += " библиотечно-информационный комплекс адрес"
    if staff_listing(low_text):
        normalized += " педагогический состав подразделения список"
    if re.search(r"\b(?:главн\w+|основн\w+) корпус\w*", low_text) and re.search(r"\b(?:адрес|улиц\w+)\b", low_text):
        normalized += " местонахождение университета юридический адрес"
    if len(words) == 1:
        expansion = SHORT_QUERY_EXPANSIONS.get(words[0].lower())
        if expansion:
            return f"{normalized} {expansion}"
    return normalized


# ---------- Ollama ----------
def embed(texts: list[str], cfg: Settings = settings, timeout: float = 120) -> list[list[float]]:
    """Эмбеддинги через Ollama /api/embed, только на CPU (num_gpu=0). Векторы нормированы."""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i : i + EMBED_BATCH]
        try:
            resp = requests.post(
                f"{cfg.ollama_url}/api/embed",
                json={"model": cfg.embedding_model, "input": batch, "options": {"num_gpu": 0}, "keep_alive": "24h"},
                timeout=timeout,
            )
        except requests.RequestException as exc:
            raise RetrievalError(f"Ollama недоступна ({cfg.ollama_url}): {exc}") from exc
        if resp.status_code == 404:
            raise RetrievalError(
                f"Модель эмбеддингов {cfg.embedding_model} не найдена: выполните `ollama pull {cfg.embedding_model}`"
            )
        if resp.status_code != 200:
            raise RetrievalError(f"Ollama /api/embed вернула {resp.status_code}: {resp.text[:200]}")
        try:
            data = resp.json()["embeddings"]
        except (ValueError, KeyError) as exc:
            raise RetrievalError(f"Неожиданный ответ Ollama /api/embed: {resp.text[:200]}") from exc
        if len(data) != len(batch):
            raise RetrievalError("Ollama вернула не столько векторов, сколько текстов")
        vectors.extend(_normalize(v) for v in data)
    return vectors


def _normalize(v: list[float]) -> list[float]:
    if not isinstance(v, list) or not v or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
        raise RetrievalError("Модель вернула некорректный вектор")
    norm = math.sqrt(sum(x * x for x in v))
    if not norm or not math.isfinite(norm):
        raise RetrievalError("Нулевая или некорректная норма вектора")
    return [x / norm for x in v]


def _dot(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise RetrievalError("Размерности векторов не совпадают. Перестройте поисковый индекс.")
    return sum(x * y for x, y in zip(a, b))


# ---------- Индекс ----------
def load_chunks(path: Path = CHUNKS_FILE) -> list[dict[str, Any]]:
    if not path.is_file():
        raise RetrievalError(f"Нет файла базы знаний: {path}")
    chunks = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise RetrievalError(f"{path.name}, строка {n}: битый JSON") from exc
            if not item.get("chunk_id") or not item.get("text"):
                raise RetrievalError(f"{path.name}, строка {n}: нет chunk_id или text")
            chunks.append(item)
    if not chunks:
        raise RetrievalError(f"База знаний пуста: {path}")
    return chunks


def passage_text(chunk: dict[str, Any]) -> str:
    """Что эмбеддим: заголовок документа + текст фрагмента (заголовок помогает поиску по теме)."""
    title = (chunk.get("title") or "").strip()
    return f"{title}\n{chunk['text']}" if title else chunk["text"]


@dataclass
class Hit:
    chunk: dict[str, Any]
    score: float
    rank: int

    def as_retrieved(self) -> dict[str, Any]:
        return {"chunk_id": self.chunk["chunk_id"], "score": round(self.score, 4), "rank": self.rank}


class Index:
    def __init__(self, chunks: list[dict[str, Any]], vectors: list[list[float]], source_hash: str):
        self.chunks = chunks
        self.vocabulary = Vocabulary(chunks, SLANG.keys() | SLANG_EXACT.keys())
        self.vectors = vectors
        self.source_hash = source_hash
        self.by_id = {c["chunk_id"]: c for c in chunks}

    @classmethod
    def build(cls, cfg: Settings = settings, path: Path = CHUNKS_FILE, cache_dir: Path = INDEX_DIR) -> "Index":
        """Загрузить индекс из кэша или посчитать эмбеддинги заново."""
        raw = path.read_bytes() if path.is_file() else b""
        chunks = load_chunks(path)
        if any(c.get("kb_version") and c["kb_version"] != cfg.kb_version for c in chunks):
            raise RetrievalError("KB_VERSION в .env не соответствует базе знаний")
        source_hash = hashlib.sha256(raw).hexdigest()
        safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", cfg.embedding_model)
        cache = cache_dir / f"{safe_model}_{source_hash[:16]}.json"
        if cache.is_file():
            try:
                data = json.loads(cache.read_text(encoding="utf-8"))
                vectors = data["vectors"]
                if (data.get("source_sha256") == source_hash and len(vectors) == len(chunks)
                        and data.get("embedding_model") == cfg.embedding_model
                        and data.get("chunk_ids") == [c["chunk_id"] for c in chunks]
                        and all(len(v) == len(vectors[0]) for v in vectors)):
                    return cls(chunks, [_normalize(v) for v in vectors], source_hash)
            except (OSError, TypeError, ValueError, KeyError, RetrievalError):
                pass  # битый кэш просто пересчитываем
        vectors = embed([passage_text(c) for c in chunks], cfg)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for old in cache_dir.glob(f"{safe_model}_*.json"):
                old.unlink(missing_ok=True)
            cache.write_text(
                json.dumps(
                    {
                        "embedding_model": cfg.embedding_model,
                        "source_sha256": source_hash,
                        "chunk_ids": [c["chunk_id"] for c in chunks],
                        "vectors": vectors,
                    }
                ),
                encoding="utf-8",
            )
        except OSError:
            pass  # без кэша индекс всё равно работает
        return cls(chunks, vectors, source_hash)

    def search(self, query: str, top_k: int, cfg: Settings = settings) -> list[Hit]:
        """top-k фрагментов по убыванию score, rank с 1."""
        query = subject(self.vocabulary.clean(query))
        qvec = embed([normalize_query(query)], cfg)[0]
        scores = [_dot(qvec, v) for v in self.vectors]
        bonus = self.vocabulary.bonuses(query, scores)
        scored = [(max(0.0, min(1.0, score + bonus.get(i, 0))), i) for i, score in enumerate(scores)]
        scored.sort(key=lambda t: (-t[0], t[1]))
        # Разнообразие выдачи: не больше max_per_doc фрагментов одного документа, иначе длинная
        # однотипная карточка (например, список контактов служб) вытесняет остальные источники.
        # Порядок по score сохраняется; при max_per_doc <= 0 ограничение выключено.
        limit = getattr(cfg, "max_chunks_per_doc", 0) or 0
        picked: list[tuple[float, int]] = []
        per_doc: dict[str, int] = {}
        for s, i in scored:
            if len(picked) >= max(top_k, 0):
                break
            doc = str(self.chunks[i].get("doc_id") or self.chunks[i].get("chunk_id"))
            if limit > 0 and per_doc.get(doc, 0) >= limit:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            picked.append((s, i))
        return [Hit(self.chunks[i], s, rank) for rank, (s, i) in enumerate(picked, 1)]


_index: Index | None = None
_index_lock = threading.Lock()


def get_index(cfg: Settings = settings) -> Index:
    """Индекс один на процесс; если база изменилась на диске, он пересоберётся."""
    global _index
    with _index_lock:
        if _index is None or _index.source_hash != _file_hash(CHUNKS_FILE):
            _index = Index.build(cfg, CHUNKS_FILE, INDEX_DIR)
        return _index


def current_kb_hash() -> str:
    """Хэш текущего файла базы: меняется при любой правке chunks.jsonl (ключ кэша ответов)."""
    return _file_hash(CHUNKS_FILE)


def _file_hash(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    idx = get_index()
    if argv[0] == "--build":
        print(f"Индекс готов: {len(idx.chunks)} фрагментов, модель {settings.embedding_model}")
        return 0
    query = " ".join(argv)
    print(f"Запрос для поиска: {normalize_query(query)}")
    for hit in idx.search(query, settings.top_k):
        print(f"{hit.rank}. {hit.score:.3f}  {hit.chunk['chunk_id']}  {hit.chunk['text'][:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
