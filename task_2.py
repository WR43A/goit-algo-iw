"""Три способи мінімізації функції Сфери у заданих межах."""

import math
import random


def sphere_function(x):
    return sum(xi ** 2 for xi in x)


def _start(bounds, iterations, epsilon):
    if not bounds or any(lo > hi for lo, hi in bounds):
        raise ValueError("Перевірте межі пошуку.")
    if iterations < 0 or epsilon <= 0:
        raise ValueError("Потрібні iterations >= 0 та epsilon > 0.")
    return [random.uniform(lo, hi) for lo, hi in bounds]


def _neighbor(point, bounds, radius):
    return [random.uniform(max(lo, x - radius), min(hi, x + radius))
            for x, (lo, hi) in zip(point, bounds)]


def _small_change(point, candidate, value, new_value, epsilon):
    return (abs(new_value - value) < epsilon
            or math.dist(point, candidate) < epsilon)


def hill_climbing(func, bounds, iterations=1000, epsilon=1e-6):
    point = _start(bounds, iterations, epsilon)
    value = func(point)
    step = max(hi - lo for lo, hi in bounds) / 4

    for _ in range(iterations):
        if step < epsilon:
            break
        best, best_value = point, value
        for i, (lo, hi) in enumerate(bounds):
            for delta in (-step, step):
                candidate = point.copy()
                candidate[i] = min(hi, max(lo, point[i] + delta))
                new_value = func(candidate)
                if new_value < best_value:
                    best, best_value = candidate, new_value

        if best_value == value:
            step /= 2
            continue
        stop = _small_change(point, best, value, best_value, epsilon)
        point, value = best, best_value
        if stop:
            break
    return point, value


def random_local_search(func, bounds, iterations=1000, epsilon=1e-6):
    point = _start(bounds, iterations, epsilon)
    value = func(point)
    radius = max(hi - lo for lo, hi in bounds) / 4
    misses = 0

    for _ in range(iterations):
        if radius < epsilon:
            break
        candidate = _neighbor(point, bounds, radius)
        new_value = func(candidate)
        if new_value < value:
            stop = _small_change(point, candidate, value, new_value, epsilon)
            point, value = candidate, new_value
            misses = 0
            if stop:
                break
        else:
            # Однієї невдалої спроби недостатньо для звуження околу.
            misses += 1
            if misses >= 5 * len(bounds):
                radius /= 2
                misses = 0
    return point, value


def simulated_annealing(func, bounds, iterations=1000, temp=1000,
                        cooling_rate=0.95, epsilon=1e-6):
    if temp < 0 or not 0 < cooling_rate < 1:
        raise ValueError("Потрібні temp >= 0 та 0 < cooling_rate < 1.")
    point = _start(bounds, iterations, epsilon)
    value = func(point)
    best, best_value = point, value
    max_radius = max(hi - lo for lo, hi in bounds) / 4

    for _ in range(iterations):
        if temp < epsilon:
            break
        radius = min(max_radius, math.sqrt(temp))
        candidate = _neighbor(point, bounds, radius)
        new_value = func(candidate)
        delta = new_value - value
        if delta <= 0 or random.random() < math.exp(-delta / temp):
            stop = _small_change(point, candidate, value, new_value, epsilon)
            point, value = candidate, new_value
            # Після вдалого кроку алгоритм може прийняти й гіршу точку.
            if value < best_value:
                best, best_value = point, value
            if stop:
                break
        temp *= cooling_rate
    return best, best_value


if __name__ == "__main__":
    bounds = [(-5, 5), (-5, 5)]
    for name, method in [
        ("Hill Climbing", hill_climbing),
        ("Random Local Search", random_local_search),
        ("Simulated Annealing", simulated_annealing),
    ]:
        # Однаковий старт для порівняння трьох методів.
        random.seed(42)
        solution, value = method(sphere_function, bounds)
        print(f"{name}:")
        print("Розв'язок:", solution, "Значення:", value)
        print()
