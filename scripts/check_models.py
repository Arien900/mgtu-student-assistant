"""Проверка, что модели эмбеддингов и LLM запускаются на ПРОЦЕССОРЕ, и замер скорости.

Модели запускаются локально через Ollama (https://ollama.com). Видеокарта принудительно
отключается параметром num_gpu=0, а после прогона скрипт проверяет через /api/ps, что
в видеопамять ничего не загружено (size_vram = 0).

Примеры (из корня репозитория, Ollama должна быть запущена):

    python scripts/check_models.py --pull
    python scripts/check_models.py --llm qwen2.5:3b qwen2.5:7b --embed bge-m3 --runs 3

Результат: таблица в консоли и файлы experiments/model_check_<дата>.md и .json.
Текстовые фрагменты ниже — СИНТЕТИЧЕСКИЕ тестовые данные, а не сведения о МГТУ.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
CPU_ONLY = {"num_gpu": 0}

# ---------- Синтетические данные для проверки (не реальные факты!) ----------
EMB_PASSAGES = [
    "Справку об обучении можно заказать в личном кабинете студента, она готовится три рабочих дня.",
    "Академическая стипендия назначается по итогам сессии студентам без троек и долгов.",
    "Пересдача экзамена проводится по направлению из деканата в установленные сроки.",
    "Заселение в общежитие проходит после заключения договора найма и медосмотра.",
    "Расписание занятий публикуется на сайте и в мобильном приложении университета.",
    "Спортивные секции работают по вечерам, запись проводится у преподавателя кафедры физвоспитания.",
]
EMB_QUERIES = [  # (вопрос, индекс правильного фрагмента)
    ("Где взять справку, что я учусь?", 0),
    ("Кому платят стипендию за хорошие оценки?", 1),
    ("Как пересдать экзамен, если не сдал?", 2),
    ("Что нужно, чтобы заселиться в общагу?", 3),
    ("Где посмотреть пары на неделю?", 4),
    ("Как записаться в спортивную секцию?", 5),
]

SYSTEM_PROMPT = (
    "Ты помощник студентов. Отвечай по-русски, кратко, только на основе КОНТЕКСТА. "
    "Если в контексте нет ответа, ответь ровно: «В базе нет данных по этому вопросу.» "
    "Ничего не придумывай."
)
CONTEXT = (
    "[1] (тестовый документ) Справку об обучении можно заказать в личном кабинете студента. "
    "Справка готовится три рабочих дня, забрать её можно в деканате с паспортом.\n"
    "[2] (тестовый документ) Академическая стипендия назначается по итогам сессии студентам, "
    "сдавшим все экзамены на «хорошо» и «отлично» без академических задолженностей."
)
LLM_CASES = [
    ("in_context", "Сколько дней делают справку об обучении и где её забрать?"),
    ("not_in_context", "Сколько стоит проживание в общежитии в месяц?"),
    ("paraphrase", "Кому дают академическую стипендию?"),
]
REFUSAL_MARKERS = ("нет данных", "нет информации", "нет сведений", "не содержит")


# ---------- Ollama ----------
class Ollama:
    def __init__(self, url: str):
        self.url = url

    def get(self, path: str, timeout: float = 10) -> dict:
        r = requests.get(self.url + path, timeout=timeout)
        r.raise_for_status()
        return r.json()

    def post(self, path: str, payload: dict, timeout: float = 600) -> dict:
        r = requests.post(self.url + path, json=payload, timeout=timeout)
        if r.status_code >= 400:
            raise RuntimeError(f"{path}: HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def installed(self) -> set[str]:
        names = set()
        for m in self.get("/api/tags").get("models", []):
            names.add(m["name"])
            if m["name"].endswith(":latest"):
                names.add(m["name"][: -len(":latest")])
        return names

    def pull(self, model: str) -> None:
        print(f"  Скачиваю {model} (может занять несколько минут)...", flush=True)
        with requests.post(self.url + "/api/pull", json={"model": model}, stream=True, timeout=3600) as r:
            r.raise_for_status()
            last = ""
            for line in r.iter_lines():
                if not line:
                    continue
                st = json.loads(line).get("status", "")
                if st != last:
                    print("   ", st, flush=True)
                    last = st

    def vram_usage(self) -> dict[str, int]:
        try:
            return {m["name"]: int(m.get("size_vram", 0)) for m in self.get("/api/ps").get("models", [])}
        except Exception:
            return {}

    def unload(self, model: str) -> None:
        try:
            self.post("/api/generate", {"model": model, "keep_alive": 0}, timeout=60)
        except Exception:
            pass


# ---------- Замеры ----------
def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def check_embedding(ol: Ollama, model: str, runs: int) -> dict:
    print(f"\n[Эмбеддинги] {model}", flush=True)
    t0 = time.perf_counter()
    first = ol.post("/api/embed", {"model": model, "input": ["прогрев"], "options": CPU_ONLY})
    load_s = time.perf_counter() - t0
    dim = len(first["embeddings"][0])

    times = []
    for _ in range(runs):
        t = time.perf_counter()
        passages = ol.post("/api/embed", {"model": model, "input": EMB_PASSAGES, "options": CPU_ONLY})["embeddings"]
        times.append(time.perf_counter() - t)
    per_text_ms = statistics.median(times) / len(EMB_PASSAGES) * 1000

    t = time.perf_counter()
    queries = ol.post("/api/embed", {"model": model, "input": [q for q, _ in EMB_QUERIES], "options": CPU_ONLY})["embeddings"]
    query_ms = (time.perf_counter() - t) / len(EMB_QUERIES) * 1000

    hits = 0
    for (q, gold), qv in zip(EMB_QUERIES, queries):
        scores = [cosine(qv, pv) for pv in passages]
        best = max(range(len(scores)), key=scores.__getitem__)
        hits += best == gold
    vram = ol.vram_usage().get(model, ol.vram_usage().get(model + ":latest", 0))
    ol.unload(model)
    res = {
        "model": model, "dim": dim, "first_call_s": round(load_s, 2),
        "ms_per_passage": round(per_text_ms, 1), "ms_per_query": round(query_ms, 1),
        "top1_synthetic": f"{hits}/{len(EMB_QUERIES)}", "vram_bytes": vram,
    }
    print("  ", res, flush=True)
    return res


def check_llm(ol: Ollama, model: str, runs: int, num_ctx: int, threads: int) -> dict:
    print(f"\n[LLM] {model}", flush=True)
    options = {**CPU_ONLY, "temperature": 0.1, "num_ctx": num_ctx, "num_predict": 256}
    if threads > 0:
        options["num_thread"] = threads
    base = {"model": model, "stream": False, "options": options, "keep_alive": "5m"}
    if model.startswith("qwen3"):
        base["think"] = False  # у Qwen3 отключаем режим рассуждений: он сильно замедляет CPU

    t0 = time.perf_counter()
    warm = ol.post("/api/chat", {**base, "messages": [{"role": "user", "content": "Ответь одним словом: привет"}]})
    load_s = time.perf_counter() - t0
    vram = ol.vram_usage().get(model, 0)

    rows, gen_tps, prompt_tps, totals = [], [], [], []
    for case, question in LLM_CASES:
        for i in range(runs):
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"КОНТЕКСТ:\n{CONTEXT}\n\nВОПРОС: {question}"},
            ]
            t = time.perf_counter()
            out = ol.post("/api/chat", {**base, "messages": messages})
            wall = time.perf_counter() - t
            ev, evd = out.get("eval_count", 0), out.get("eval_duration", 0) or 1
            pc, pcd = out.get("prompt_eval_count", 0), out.get("prompt_eval_duration", 0) or 1
            gen_tps.append(ev / (evd / 1e9))
            if pc > 1:
                prompt_tps.append(pc / (pcd / 1e9))
            totals.append(wall)
            if i == 0:
                text = out["message"]["content"].strip()
                refused = any(m in text.lower() for m in REFUSAL_MARKERS)
                rows.append({"case": case, "question": question, "answer": text, "refused": refused,
                             "seconds": round(wall, 1)})
                print(f"   [{case}] {wall:.1f} с: {text[:160]!r}", flush=True)
    ol.unload(model)
    res = {
        "model": model,
        "load_and_first_reply_s": round(load_s, 1),
        "gen_tokens_per_s": round(statistics.median(gen_tps), 1),
        "prompt_tokens_per_s": round(statistics.median(prompt_tps), 1) if prompt_tps else None,
        "median_answer_s": round(statistics.median(totals), 1),
        "max_answer_s": round(max(totals), 1),
        "vram_bytes": vram,
        "refused_when_no_data": next(r["refused"] for r in rows if r["case"] == "not_in_context"),
        "answered_when_data": not next(r["refused"] for r in rows if r["case"] == "in_context"),
        "samples": rows,
        "_warmup_reply": warm.get("message", {}).get("content", "")[:50],
    }
    return res


def hardware_info() -> dict:
    info = {"os": platform.platform(), "cpu": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version()}
    try:
        import psutil  # необязательная зависимость
        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        info["ram_gb"] = None
    return info


def to_markdown(hw: dict, emb: list[dict], llm: list[dict], ollama_ver: str) -> str:
    lines = [
        f"## Проверка моделей на CPU ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        f"Железо: {hw['cpu']}, логических ядер: {hw['logical_cpus']}, ОЗУ: {hw['ram_gb'] or 'н/д'} ГБ, "
        f"ОС: {hw['os']}, Python {hw['python']}, Ollama {ollama_ver}. GPU отключён (num_gpu=0).",
        "",
    ]
    if emb:
        lines += ["### Эмбеддинги", "",
                  "| Модель | Размерность | Первый вызов, с | мс/фрагмент | мс/запрос | top-1 (синт.) | VRAM |",
                  "|---|---|---|---|---|---|---|"]
        for e in emb:
            lines.append(f"| {e['model']} | {e['dim']} | {e['first_call_s']} | {e['ms_per_passage']} | "
                         f"{e['ms_per_query']} | {e['top1_synthetic']} | {e['vram_bytes']} |")
        lines.append("")
    if llm:
        lines += ["### Языковые модели", "",
                  "| Модель | Загрузка+1-й ответ, с | Генерация, ток/с | Чтение промпта, ток/с | "
                  "Медиана ответа, с | Макс., с | Отказ без данных | Ответ при данных | VRAM |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for m in llm:
            if "error" in m:
                lines.append(f"| {m['model']} | ошибка: {m['error']} |||||||| ")
                continue
            yn = lambda v: "да" if v else "нет"  # noqa: E731
            lines.append(f"| {m['model']} | {m['load_and_first_reply_s']} | {m['gen_tokens_per_s']} | "
                         f"{m['prompt_tokens_per_s']} | {m['median_answer_s']} | {m['max_answer_s']} | "
                         f"{yn(m['refused_when_no_data'])} | {yn(m['answered_when_data'])} | {m['vram_bytes']} |")
        lines += ["", "Примеры ответов (первый прогон):", ""]
        for m in llm:
            for s in m.get("samples", []):
                lines.append(f"- **{m['model']}**, {s['case']}: {s['answer'][:200]!r} ({s['seconds']} с)")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Проверка моделей на CPU через Ollama")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--llm", nargs="*", default=["qwen2.5:3b", "qwen2.5:7b"])
    ap.add_argument("--embed", nargs="*", default=["bge-m3"])
    ap.add_argument("--runs", type=int, default=3, help="повторов каждого вопроса для медианы")
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=0, help="потоков CPU (0 = авто)")
    ap.add_argument("--pull", action="store_true", help="скачать недостающие модели")
    args = ap.parse_args()

    ol = Ollama(args.url)
    try:
        ver = ol.get("/api/version").get("version", "?")
    except Exception:
        print(f"Ollama не отвечает по адресу {args.url}. Установите её с https://ollama.com и запустите.")
        return 2
    print(f"Ollama {ver} доступна: {args.url}")

    have = ol.installed()
    for m in args.embed + args.llm:
        if m not in have:
            if args.pull:
                ol.pull(m)
            else:
                print(f"Модель {m} не скачана. Выполните: ollama pull {m}  (или запустите скрипт с --pull)")
                return 2

    hw = hardware_info()
    emb_res = [check_embedding(ol, m, args.runs) for m in args.embed]
    llm_res = []
    for m in args.llm:
        try:
            llm_res.append(check_llm(ol, m, args.runs, args.num_ctx, args.threads))
        except Exception as exc:
            print(f"  Ошибка {m}: {exc}")
            llm_res.append({"model": m, "error": str(exc)[:200]})

    md = to_markdown(hw, emb_res, llm_res, ver)
    out_dir = ROOT / "experiments"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    (out_dir / f"model_check_{stamp}.md").write_text(md, encoding="utf-8")
    (out_dir / f"model_check_{stamp}.json").write_text(
        json.dumps({"hardware": hw, "ollama": ver, "embeddings": emb_res, "llm": llm_res},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + md)
    print(f"Сохранено: experiments/model_check_{stamp}.md (+ .json). Перенесите таблицу в docs/experiments.md.")
    if any(x.get("vram_bytes") for x in emb_res + llm_res):
        print("ВНИМАНИЕ: часть модели оказалась в видеопамяти. Проверьте num_gpu=0 / переменную CUDA_VISIBLE_DEVICES.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
