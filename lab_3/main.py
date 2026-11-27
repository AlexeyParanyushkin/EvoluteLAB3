import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OBJECTIVES = ("makespan", "imbalance", "cost")


class Assignment:
    def __init__(self, data):
        self.work = np.array(data["work"])
        self.speed = np.array(data["speed"])
        self.capacity = np.array(data["capacity"])
        self.unit_cost = np.array(data["unit_cost"])
        self.slots = np.repeat(np.arange(len(self.speed)), self.capacity)

        total = self.work.sum()
        longest = max(
            np.sort(self.work)[-limit:].sum() / speed
            for limit, speed in zip(self.capacity, self.speed)
        )
        self.lower = np.array([total / self.speed.sum(), 0, total * min(self.unit_cost)])
        self.upper = np.array([longest, longest / 2, total * max(self.unit_cost)])

    def evaluate(self, assignments):
        work_by_worker = (assignments[:, :, None] == np.arange(len(self.speed)))
        work_by_worker = (work_by_worker * self.work[None, :, None]).sum(axis=1)
        loads = work_by_worker / self.speed
        return np.column_stack((
            loads.max(axis=1), loads.std(axis=1), work_by_worker @ self.unit_cost
        )).round(10)

    def initialize(self, size, rng):
        return np.array([rng.permutation(self.slots)[:len(self.work)] for _ in range(size)])

    def repair(self, child, rng):
        counts = np.bincount(child, minlength=len(self.capacity))
        for worker in np.flatnonzero(counts > self.capacity):
            excess = counts[worker] - self.capacity[worker]
            positions = rng.choice(np.flatnonzero(child == worker), size=excess, replace=False)
            vacancies = np.repeat(np.arange(len(counts)), np.maximum(self.capacity - counts, 0))
            targets = rng.choice(vacancies, size=excess, replace=False)
            child[positions] = targets
            counts[worker] -= excess
            counts += np.bincount(targets, minlength=len(self.capacity))


def dominates_matrix(values):
    return (values[:, None] <= values).all(axis=2) & (values[:, None] < values).any(axis=2)


def fronts(values):
    dominates = dominates_matrix(values)
    remaining_dominators = dominates.sum(axis=0)
    front = np.flatnonzero(remaining_dominators == 0)
    while front.size:
        yield front
        remaining_dominators[front] = -1
        remaining_dominators -= dominates[front].sum(axis=0)
        front = np.flatnonzero(remaining_dominators == 0)


def crowding(values):
    distances = np.zeros(len(values))
    if len(values) <= 2:
        distances[:] = np.inf
        return distances
    for column in values.T:
        order = np.argsort(column, kind="stable")
        sorted_values = column[order]
        span = sorted_values[-1] - sorted_values[0]
        if span > 0:
            distances[order[[0, -1]]] = np.inf
            distances[order[1:-1]] += (sorted_values[2:] - sorted_values[:-2]) / span
    return distances


def nsga_order(values, rng):
    ordered = []
    for front in fronts(values):
        front = rng.permutation(front)
        distance = crowding(values[front])
        ordered.extend(front[np.argsort(-distance, kind="stable")])
    return np.array(ordered)


def offspring(model, population, config, rng):
    size = len(population)
    # Population is ordered by selection priority. A tournament picks the earlier rank.
    parents = rng.integers(size, size=(size, 2, 2)).min(axis=2)
    children = population[parents[:, 0]].copy()
    for child, (_, second) in zip(children, parents):
        if rng.random() < config["crossover_probability"]:
            mask = rng.random(len(child)) < 0.5
            child[mask] = population[second, mask]
        if rng.random() < config["mutation_probability"]:
            if rng.random() < config["swap_probability"]:
                first, second = rng.choice(len(child), size=2, replace=False)
                child[first], child[second] = child[second], child[first]
            else:
                index = rng.integers(len(child))
                offset = rng.integers(1, len(model.speed))
                child[index] = (child[index] + offset) % len(model.speed)
        model.repair(child, rng)
    return children


def evolve(model, initial, config, batches, rng, weights=None):
    population = initial
    values = model.evaluate(population)
    size = len(population)
    for batch in range(batches):
        if weights is None:
            order = nsga_order(values, rng)
        else:
            normalized = (values - model.lower) / (model.upper - model.lower)
            order = np.argsort(normalized @ weights, kind="stable")
        selected = order[:size]
        population, values = population[selected], values[selected]
        if batch + 1 < batches:
            children = offspring(model, population, config, rng)
            population = np.concatenate((population, children))
            values = np.concatenate((values, model.evaluate(children)))
    return population, values


def pareto_indices(values):
    unique, indices = np.unique(values, axis=0, return_index=True)
    # Sorted first criterion rules out domination by a later, distinct point.
    front = []
    for index, point in enumerate(unique):
        if not front or not np.all(unique[front][:, 1:] <= point[1:], axis=1).any():
            front.append(index)
    return indices[front]


def hypervolume(values, model):
    points = (values - model.lower) / (model.upper - model.lower)
    reference = 1.05
    volume = 0.0
    active = []
    order = points[np.argsort(points[:, 0], kind="stable")]
    edges = np.r_[order[:, 0], reference]
    for i, (_, y, z) in enumerate(order):
        active.append((y, z))
        width = edges[i + 1] - edges[i]
        if width > 0:
            nearest_z = reference
            for left, bottom in sorted(active):
                if bottom < nearest_z:
                    volume += width * (reference - left) * (nearest_z - bottom)
                    nearest_z = bottom
    return volume


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="ЛР-3. Распределение заявок")
    parser.add_argument("--seed", type=int, help="один запуск с указанным seed")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    data = json.loads((ROOT / "data.json").read_text(encoding="utf-8-sig"))
    if config["batches"] % len(config["weights"]):
        raise ValueError("Число пакетов оценок должно делиться на число наборов весов")
    model = Assignment(data)
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = range(config["first_seed"], config["first_seed"] + config["runs"])
    if args.seed is not None:
        seeds = [args.seed]
    run_rows, solution_rows = [], []

    for seed in seeds:
        seed_sequences = np.random.SeedSequence(seed).spawn(2 + len(config["weights"]))
        initial = model.initialize(config["population"], np.random.default_rng(seed_sequences[0]))
        for method in ("nsga2", "weighted"):
            started = time.perf_counter()
            labels = [""] * config["population"]
            if method == "nsga2":
                genomes, values = evolve(
                    model, initial, config, config["batches"], np.random.default_rng(seed_sequences[1])
                )
            else:
                batches = config["batches"] // len(config["weights"])
                winners, objectives = [], []
                for i, weights in enumerate(config["weights"]):
                    genomes, values = evolve(
                        model, initial, config, batches,
                        np.random.default_rng(seed_sequences[2 + i]), np.array(weights)
                    )
                    winners.append(genomes[0])
                    objectives.append(values[0])
                genomes, values = np.array(winners), np.array(objectives)
                labels = list(range(1, len(winners) + 1))
            seconds = time.perf_counter() - started
            front = pareto_indices(values)
            minimum = values[front].min(axis=0)
            run_rows.append({
                "method": method, "seed": seed,
                "evaluations": config["population"] * config["batches"],
                "seconds": round(seconds, 6), "front_size": len(front),
                "hypervolume": hypervolume(values[front], model),
                **dict(zip(OBJECTIVES, minimum))
            })
            for index in (front if method == "nsga2" else range(len(genomes))):
                solution_rows.append({
                    "method": method, "seed": seed, "weight_set": labels[index],
                    **dict(zip(OBJECTIVES, values[index])),
                    **{f"task_{i}": int(w) + 1 for i, w in enumerate(genomes[index], 1)}
                })
        print(f"seed {seed}: выполнены оба метода", flush=True)

    write_csv(args.output / "runs.csv", run_rows)
    write_csv(args.output / "solutions.csv", solution_rows)
    (args.output / "scales.json").write_text(json.dumps({
        "objectives": OBJECTIVES, "lower": model.lower.tolist(),
        "upper": model.upper.tolist(), "hypervolume_reference": [1.05] * 3
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
