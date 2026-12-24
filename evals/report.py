"""Сгенерировать Markdown-результаты по реальным сохранённым прогонам."""
import argparse
import json
from pathlib import Path
from collections import Counter

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary")
    parser.add_argument("traces")
    parser.add_argument("--out", default="results/REPORT_RESULTS.md")
    args = parser.parse_args()
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in Path(args.traces).read_text(encoding="utf-8").splitlines()]
    lines = ["# Результаты модельного eval", "",
             f"Модель: {summary['model']}; кейсов: {summary['n_cases']}; повторов: {summary['runs_per_case']}.", "",
             "| Версия | Группа | Успехи | Доля | Токенов (сред.) | Секунд (сред.) | Шагов (сред.) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary["metrics"]:
        lines.append(f"| {row['variant']} | {row['group']} | {row['passed']}/{row['n']} | "
                     f"{row['success_rate']:.1%} | {row['avg_tokens'] if row['avg_tokens'] is not None else 'нет данных'} "
                     f"| {row['avg_seconds']} | {row['avg_steps']} |")
    lines += ["", "## Типы ошибок", ""]
    for variant in summary["variants"]:
        counts = Counter(failure for row in rows if row["variant"] == variant for failure in row["failures"])
        lines += [f"### {variant}", ""]
        lines += [f"- {name}: {count}" for name, count in counts.most_common()] or ["- Нет зафиксированных ошибок."]
    lines += ["", "## Примеры неуспешных прогонов", ""]
    for variant in summary["variants"]:
        failures = [r for r in rows if r["variant"] == variant and not r["passed"]]
        for row in failures[:5]:
            lines += [f"**{variant}, кейс {row['case_id']}, повтор {row['repeat']}.**",
                      "", f"Запрос: {row['task']}", "", f"Ответ: {row['answer']}",
                      "", f"Проверки не пройдены: {', '.join(row['failures'])}", ""]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(path)

if __name__ == "__main__":
    main()
