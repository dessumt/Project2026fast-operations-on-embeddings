"""Generate Markdown tables and a static figure from measured pytest-benchmark JSON."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("docs/measurements.md"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Выполненные измерения",
        "",
        "Автоматический отчёт из pytest-benchmark JSON. "
        "Это синтетические матрицы, а не результаты работы модели. "
        "Медианы включают проверки входов и приведение dtype; прогрев исключён.",
        "",
    ]
    for source in args.inputs:
        data = json.loads(source.read_text(encoding="utf-8"))
        machine = data.get("machine_info", {})
        lines += [
            f"## {source.stem}",
            "",
            f"Источник: `results/{source.name}`. "
            f"Python {machine.get('python_version', '?')}; {machine.get('system', '?')}; "
            f"CPU: {machine.get('cpu', {}).get('brand_raw', machine.get('processor', '?'))}.",
            "",
            "| Операция | Бэкенд | N × d | dtype / порядок | Потоки | Блок | "
            "Медиана, мс | Первый вызов, мс |",
            "|---|---|---:|---|---:|---:|---:|---:|",
        ]
        labels, timings = [], []
        for item in data["benchmarks"]:
            info, stats = item["extra_info"], item["stats"]
            lines.append(
                f"| {info['operation']} | {info['backend']} | {info['n']} × {info['d']} | "
                f"{info['dtype']} / {info['order']} | {info['threads']} | {info['block_size']} | "
                f"{stats['median'] * 1000:.3f} | {info['warmup_seconds'] * 1000:.3f} |"
            )
            labels.append(
                f"{info['operation']} / {info['backend']} / {info['n']} / "
                f"{info['dtype']} {info['order']} t={info['threads']} b={info['block_size']}"
            )
            timings.append(stats["median"] * 1000)
        fig, ax = plt.subplots(figsize=(11, max(4, len(labels) * 0.30)))
        ax.barh(labels, timings, color="#237a9c")
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("Median time, milliseconds (log scale; lower is better)")
        ax.set_title(f"FastEmbedOps — {source.stem}")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout()
        figure = args.output.parent / f"{source.stem}.png"
        fig.savefig(figure, dpi=140)
        plt.close(fig)
        lines += ["", f"![Время операций: {source.stem}]({figure.name})", ""]
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
