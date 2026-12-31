import io
import random
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from task_1 import Teacher, create_schedule, print_schedule, subjects, teachers
from task_2 import (
    hill_climbing, random_local_search, simulated_annealing, sphere_function,
)


class ScheduleTests(unittest.TestCase):
    def test_assignments(self):
        plan = create_schedule(subjects, teachers)
        self.assertEqual(
            [(t.last_name, t.assigned_subjects) for t in plan],
            [("Шевченко", {"Біологія", "Хімія"}),
             ("Бондаренко", {"Фізика", "Інформатика"}),
             ("Іваненко", {"Математика"})],
        )
        for t in plan:
            self.assertLessEqual(t.assigned_subjects, t.can_teach_subjects)

    def test_age_breaks_tie(self):
        plan = create_schedule({"Математика"}, [teachers[2], teachers[0]])
        self.assertEqual(plan[0].age, 45)

    def test_coverage_before_age(self):
        older = Teacher("Олег", "Коваль", 55, "", {"A", "B"})
        younger = Teacher("Іван", "Лис", 25, "", {"A", "C", "D"})
        plan = create_schedule({"A", "B"}, [younger, older])
        self.assertEqual([t.age for t in plan], [55])

    def test_impossible_schedule(self):
        plan = create_schedule(subjects | {"Історія"}, teachers)
        self.assertIsNone(plan)
        out = io.StringIO()
        with redirect_stdout(out):
            print_schedule(plan)
        self.assertIn("Неможливо покрити всі предмети", out.getvalue())

    def test_empty_schedule(self):
        self.assertEqual(create_schedule(set(), teachers), [])
        self.assertIsNone(create_schedule(subjects, []))

    def test_repeated_calls(self):
        first = create_schedule(subjects, teachers)
        create_schedule({"Хімія"}, teachers)
        self.assertEqual(first[0].assigned_subjects, {"Хімія", "Біологія"})
        self.assertTrue(all(not t.assigned_subjects for t in teachers))


class SearchTests(unittest.TestCase):
    methods = (hill_climbing, random_local_search, simulated_annealing)
    bounds = [(-5, 5), (-5, 5)]

    def setUp(self):
        state = random.getstate()
        self.addCleanup(random.setstate, state)
        random.seed(42)

    def test_sphere(self):
        self.assertEqual(sphere_function([-3, 4, 0]), 25)
        self.assertEqual(sphere_function([0, 0]), 0)

    def test_convergence(self):
        for method in self.methods:
            for seed in range(30):
                with self.subTest(method=method.__name__, seed=seed):
                    random.seed(seed)
                    x, value = method(sphere_function, self.bounds)
                    self.assertAlmostEqual(value, sphere_function(x))
                    self.assertLess(value, 0.001)

    def test_every_evaluation_in_bounds(self):
        bounds = [(-2, -1), (1, 4), (2, 2)]

        def objective(x):
            self.assertEqual(len(x), len(bounds))
            for v, (lo, hi) in zip(x, bounds):
                self.assertTrue(lo <= v <= hi)
            return sphere_function(x)

        for method in self.methods:
            x, val = method(objective, bounds)
            self.assertAlmostEqual(val, objective(x))

    def test_zero_iterations(self):
        for method in self.methods:
            with patch("task_2.random.uniform", side_effect=[1, -2]):
                self.assertEqual(method(sphere_function, self.bounds, iterations=0),
                                 ([1, -2], 5))

    def test_iteration_limit(self):
        for method in self.methods:
            points = []

            def objective(x):
                points.append(x)
                return sphere_function(x)

            method(objective, self.bounds, iterations=1)
            self.assertEqual(len(points), 5 if method is hill_climbing else 2)

    def test_small_improvement_stops_search(self):
        for method in self.methods:
            points = []

            def objective(x):
                points.append(x)
                return 1.0 if len(points) == 1 else 0.9999999

            method(objective, self.bounds)
            self.assertEqual(len(points), 5 if method is hill_climbing else 2)

    def test_low_temperature(self):
        with patch("task_2.random.uniform", side_effect=[1, -2]):
            result = simulated_annealing(sphere_function, self.bounds, temp=1e-8)
            self.assertEqual(result, ([1, -2], 5))

    def test_annealing_retains_best(self):
        with patch("task_2.random.uniform", side_effect=[1, 0, 0, 0, 1, 1]), \
                patch("task_2.random.random", return_value=0):
            result = simulated_annealing(sphere_function, self.bounds, iterations=2)
            self.assertEqual(result, ([0, 0], 0))

    def test_invalid_parameters(self):
        for method in self.methods:
            with self.assertRaises(ValueError):
                method(sphere_function, [(3, 1)])
            with self.assertRaises(ValueError):
                method(sphere_function, self.bounds, epsilon=0)
        with self.assertRaises(ValueError):
            simulated_annealing(sphere_function, self.bounds, cooling_rate=1)


if __name__ == "__main__":
    unittest.main()
