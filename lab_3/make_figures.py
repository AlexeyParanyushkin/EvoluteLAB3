import csv
import json
import statistics
from itertools import combinations

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from main import OBJECTIVES, ROOT, pareto_indices, write_csv


RESULTS = ROOT / "results"
LABELS = ["Срок, ч", "Разброс загрузки, ч", "Стоимость, у. е."]


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def objective_values(rows):
    return np.array([[float(row[key]) for key in OBJECTIVES] for row in rows])


def summarize(runs):
    rows = []
    for method in ("nsga2", "weighted"):
        group = [row for row in runs if row["method"] == method]
        for metric in (*OBJECTIVES, "hypervolume", "front_size", "seconds"):
            values = [float(row[metric]) for row in group]
            rows.append({
                "method": method, "metric": metric, "min": min(values),
                "mean": statistics.mean(values), "median": statistics.median(values),
                "std": statistics.stdev(values) if len(values) > 1 else "",
                "max": max(values)
            })
    write_csv(RESULTS / "summary.csv", rows)


def draw_front(values, rows, front, selected):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    for (i, j), ax in zip(combinations(range(3), 2), axes):
        ax.scatter(values[front, i], values[front, j], s=16, alpha=0.55,
                   color="#14646a", label="Недоминируемые в объединении")
        weighted = np.array([row["method"] == "weighted" for row in rows])
        ax.scatter(values[weighted, i], values[weighted, j], s=24, marker="+",
                   color="#ad5b25", label="Победители взвешенной суммы")
        ax.scatter(values[selected, i], values[selected, j], s=57, facecolors="none",
                   edgecolors="#252334", linewidths=1.4, label="Выбранные решения")
        ax.set(xlabel=LABELS[i], ylabel=LABELS[j])
        ax.grid(alpha=0.22)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    fig.savefig(RESULTS / "pareto.png", dpi=170)
    plt.close(fig)


def draw_algorithm():
    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    ax.set(xlim=(0, 10), ylim=(-0.45, 8.55))
    ax.axis("off")
    steps = [
        "Допустимая начальная популяция и оценка трёх целей",
        "Ранги Парето и расстояние до скопления",
        "Турнирный отбор, кроссовер, мутация и ремонт",
        "Оценка потомков и объединение с родителями",
        "Заполнение новой популяции по рангу и расстоянию",
        "Бюджет оценок исчерпан?",
        "Первый фронт последней популяции"
    ]
    positions = [8, 6.75, 5.5, 4.25, 3, 1.75, 0.45]
    for i, (step, height) in enumerate(zip(steps, positions)):
        ax.text(4.6, height, step, ha="center", va="center", fontsize=11,
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "#edf5f4",
                      "edgecolor": "#477170"})
        if i:
            ax.annotate("", (4.6, height + 0.34), (4.6, positions[i - 1] - 0.32),
                        arrowprops={"arrowstyle": "->", "color": "#343940"})
    ax.plot([6.25, 9.4, 9.4], [1.75, 1.75, 6.75], color="#343940", lw=1)
    ax.annotate("", (7.4, 6.75), (9.4, 6.75),
                arrowprops={"arrowstyle": "->", "color": "#343940"})
    ax.text(7.5, 1.93, "нет", fontsize=10)
    ax.text(4.85, 1.15, "да", fontsize=10)
    fig.savefig(RESULTS / "algorithm.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    summarize(read_csv("runs.csv"))
    rows = read_csv("solutions.csv")
    values = objective_values(rows)
    front = pareto_indices(values)
    write_csv(RESULTS / "pareto.csv", [rows[i] for i in front])
    candidates = values[front]
    best = candidates.min(axis=0)
    spans = candidates.max(axis=0) - best
    normalized = (candidates - best) / np.where(spans > 0, spans, 1)
    fastest = min(range(len(front)), key=lambda i: tuple(candidates[i]))
    cheapest = int(np.argmin(candidates[:, 2]))
    on_time = np.flatnonzero(candidates[:, 0] <= 90)
    deadline = on_time[np.argmin(candidates[on_time, 2])]
    chosen = [fastest, cheapest, deadline]
    compromise = next(index for index in np.argsort(np.linalg.norm(normalized, axis=1))
                      if index not in chosen)
    selected = front[chosen + [compromise]]
    names = ["shortest", "cheapest", "deadline_90h", "compromise"]
    write_csv(RESULTS / "representatives.csv", [
        {"solution": name, **rows[index]} for name, index in zip(names, selected)
    ])

    data = json.loads((ROOT / "data.json").read_text(encoding="utf-8-sig"))
    details = []
    for name, index in zip(names, selected):
        for worker, speed in enumerate(data["speed"], 1):
            tasks = [i for i in range(1, len(data["work"]) + 1)
                     if int(rows[index][f"task_{i}"]) == worker]
            work = sum(data["work"][i - 1] for i in tasks)
            details.append({
                "solution": name, "worker": worker, "tasks": " ".join(map(str, tasks)),
                "task_count": len(tasks), "load_hours": work / speed,
                "cost": work * data["unit_cost"][worker - 1]
            })
    write_csv(RESULTS / "assignments.csv", details)
    draw_front(values, rows, front, selected)
    draw_algorithm()


if __name__ == "__main__":
    main()
