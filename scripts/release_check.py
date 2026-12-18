"""Одна команда для проверки проекта. По умолчанию только локальные проверки."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="диагностика ВК и Ollama, 12 пробных вопросов")
    mode.add_argument("--full", action="store_true", help="прогон 100 вопросов с Ollama и расчёт метрик без ВК")
    args = parser.parse_args(argv)
    steps = [
        ["scripts/validate_benchmark.py"],
        ["scripts/validate_scenarios.py", "benchmark/scenarios.csv"],
        ["scripts/kb_stats.py"],
        ["-m", "pytest", "-q"],
    ]
    if args.smoke:
        steps += [["scripts/doctor.py", "--answer"], ["scripts/run_benchmark.py", "--smoke", "--out-dir", "logs"]]
    if args.full:
        steps.append(["scripts/doctor.py", "--no-vk", "--answer"])
    for step in steps:
        print("\n>", "python", *step, flush=True)
        result = subprocess.run([sys.executable, *step], cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"})
        if result.returncode:
            print("Проверка остановлена. Исправьте ошибку выше.")
            return result.returncode
    if args.full:
        sys.path.insert(0, str(ROOT))
        from scripts import calc_metrics, run_benchmark

        folder = ROOT / "benchmark"
        try:
            csv_path, json_path, meta = run_benchmark.run(folder / "scenarios.csv", folder, progress=True)
        except (OSError, ValueError) as exc:
            print(f"Ошибка основного прогона: {exc}")
            return 1
        print("Файлы прогона", csv_path, json_path, sep="\n")
        if not meta["kb_unchanged"] or not meta["scenarios_unchanged"] or meta["kb_version_from_answer"] != [meta["kb_version"]]:
            print("Входные данные изменились или версии базы не совпали. Повторите прогон.")
            return 2
        from scripts import review
        try:
            review.save(csv_path)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            print(f"Не удалось создать HTML для сверки. Проверьте пару CSV и JSON. {exc}")
            return 2
        code = calc_metrics.main([str(csv_path)])
        print("Разметьте correct, faithful, hallucination и refusal_ok на копии пары CSV и JSON.")
        return 2 if meta["errors_count"] else code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
