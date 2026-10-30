from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .plotting import plot_ga_heatmap
from .schemas import GAResult, MethodImportanceResult


def compute_spearman_matrix(rank_frame: pd.DataFrame) -> np.ndarray:
    return rank_frame.corr(method="spearman").abs().fillna(0.0).to_numpy()


def generate_target_matrix(n: int, decay_rate: float = 0.04) -> np.ndarray:
    target = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            distance = abs((n - 1) - (i + j))
            target[i, j] = max(0.0, 1.0 - decay_rate * distance)
    return target


def compute_loss(matrix: np.ndarray, target: np.ndarray) -> float:
    high = target > 0.5
    high_diff = np.maximum(target - matrix, 0.0)
    low_diff = np.maximum(matrix - target, 0.0)
    return float(np.sum(np.where(high, high_diff**2, low_diff**2)))


def _order_loss(order: list[int], matrix: np.ndarray, target: np.ndarray) -> float:
    reordered = np.fliplr(matrix[np.ix_(order, order)])
    return compute_loss(reordered, target)


def _crossover(parent1: list[int], parent2: list[int], rng: random.Random) -> list[int]:
    a, b = sorted(rng.sample(range(len(parent1)), 2))
    child: list[int | None] = [None] * len(parent1)
    child[a:b + 1] = parent1[a:b + 1]
    fill = [gene for gene in parent2 if gene not in child]
    iterator = iter(fill)
    return [next(iterator) if gene is None else gene for gene in child]


def _two_opt(order: list[int], matrix: np.ndarray, target: np.ndarray) -> tuple[list[int], float]:
    best = order[:]
    best_loss = _order_loss(best, matrix, target)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:]
                candidate[i], candidate[j] = candidate[j], candidate[i]
                loss = _order_loss(candidate, matrix, target)
                if loss + 1e-12 < best_loss:
                    best, best_loss, improved = candidate, loss, True
    return best, best_loss


def _cluster_neighbors(order_names: list[str], reordered_corr: np.ndarray) -> tuple[list[dict[str, Any]], list[float]]:
    n = len(order_names)
    if n == 1:
        return [{"name": "Cluster 1", "methods": order_names, "positions": [0]}], []
    adjacent = [float(reordered_corr[i, i + 1]) for i in range(n - 1)]
    edges: set[tuple[int, int]] = set()
    for i in range(n):
        if i == 0:
            neighbor = 1
        elif i == n - 1:
            neighbor = n - 2
        else:
            left, right = reordered_corr[i, i - 1], reordered_corr[i, i + 1]
            neighbor = i - 1 if left >= right else i + 1
        edges.add(tuple(sorted((i, neighbor))))
    adjacency = {i: set() for i in range(n)}
    for left, right in edges:
        adjacency[left].add(right); adjacency[right].add(left)
    clusters: list[dict[str, Any]] = []
    seen: set[int] = set()
    for start in range(n):
        if start in seen:
            continue
        stack, component = [start], []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node); component.append(node); stack.extend(adjacency[node] - seen)
        component.sort()
        clusters.append({
            "name": f"Cluster {len(clusters) + 1}",
            "methods": [order_names[i] for i in component],
            "positions": component,
        })
    return clusters, adjacent


def run_ga(methods: list[MethodImportanceResult], mode: str, output_dir: Path, log: Callable) -> GAResult:
    successful = [method for method in methods if method.success]
    if len(successful) < 2:
        return GAResult(success=False, error="GA 至少需要两个成功方法")
    frame = pd.DataFrame({m.name: m.ga_ranks for m in successful}, index=successful[0].feature_names)
    matrix = compute_spearman_matrix(frame)
    n = len(successful)
    target = generate_target_matrix(n)
    pop_size, generations, stagnation_limit = (600, 5000, 80) if mode == "full" else (80, 250, 35)
    rng = random.Random(42)
    population = [rng.sample(range(n), n) for _ in range(pop_size)]
    best_order, best_loss, stagnation, completed = population[0], float("inf"), 0, 0
    for generation in range(generations):
        losses = [_order_loss(individual, matrix, target) for individual in population]
        indices = np.argsort(losses)
        elites = [population[i][:] for i in indices[:max(2, pop_size // 2)]]
        current = float(losses[indices[0]])
        if current + 1e-12 < best_loss:
            best_order, best_loss, stagnation = elites[0][:], current, 0
        else:
            stagnation += 1
        completed = generation + 1
        if generation % 25 == 0:
            log("info", f"GA 第 {generation} 代，当前最优 loss={best_loss:.6f}", {"stage": "ga", "generation": generation, "loss": best_loss})
        if stagnation >= stagnation_limit:
            break
        offspring = []
        while len(offspring) < pop_size - len(elites):
            p1, p2 = rng.sample(elites, 2)
            child = _crossover(p1, p2, rng) if rng.random() < 0.8 else rng.choice([p1, p2])[:]
            if rng.random() < 0.2:
                i, j = rng.sample(range(n), 2); child[i], child[j] = child[j], child[i]
            offspring.append(child)
        population = elites + offspring
    best_order, best_loss = _two_opt(best_order, matrix, target)
    order_names = [successful[i].name for i in best_order]
    reordered = matrix[np.ix_(best_order, best_order)]
    clusters, adjacent = _cluster_neighbors(order_names, reordered)
    (output_dir / "ga").mkdir(parents=True, exist_ok=True)
    plot_name, target_name = "ga/ga_spearman.png", "ga/ga_target.png"
    plot_ga_heatmap(reordered, order_names, output_dir / plot_name)
    plot_ga_heatmap(np.fliplr(target), order_names, output_dir / target_name)
    pd.DataFrame(reordered, index=order_names, columns=order_names).to_csv(output_dir / "ga/correlation_matrix.csv")
    return GAResult(
        success=True, method_order=order_names, method_clusters=clusters, loss=best_loss,
        generations=completed, correlation_matrix=reordered.tolist(), adjacent_correlations=adjacent,
        plot=plot_name, target_plot=target_name,
    )
