"""Складання розкладу за допомогою жадібного покриття множини."""

from dataclasses import dataclass, field, replace


@dataclass
class Teacher:
    first_name: str
    last_name: str
    age: int
    email: str
    can_teach_subjects: set[str]
    assigned_subjects: set[str] = field(default_factory=set)


def create_schedule(subjects, teachers):
    """Повертає розклад або None, якщо хоча б один предмет не має викладача."""
    remaining = set(subjects)
    candidates = list(teachers)
    schedule = []

    while remaining:
        best = None
        covered = set()
        for teacher in candidates:
            new = teacher.can_teach_subjects & remaining
            if not new:
                continue
            if (best is None or len(new) > len(covered)
                    or (len(new) == len(covered) and teacher.age < best.age)):
                best, covered = teacher, new

        if best is None:
            return None

        # Кожен розклад має власні призначення, навіть за повторного запуску.
        schedule.append(replace(best, assigned_subjects=covered))
        remaining -= covered
        candidates.remove(best)

    return schedule


def print_schedule(schedule):
    if schedule is None:
        print("Неможливо покрити всі предмети наявними викладачами.")
        return

    print("Розклад занять:")
    for teacher in schedule:
        print(f"{teacher.first_name} {teacher.last_name}, {teacher.age} років, "
              f"email: {teacher.email}")
        print("   Викладає предмети:", ", ".join(sorted(teacher.assigned_subjects)))


subjects = {"Математика", "Фізика", "Хімія", "Інформатика", "Біологія"}
teachers = [
    Teacher("Олександр", "Іваненко", 45, "o.ivanenko@example.com",
            {"Математика", "Фізика"}),
    Teacher("Марія", "Петренко", 38, "m.petrenko@example.com", {"Хімія"}),
    Teacher("Сергій", "Коваленко", 50, "s.kovalenko@example.com",
            {"Інформатика", "Математика"}),
    Teacher("Наталія", "Шевченко", 29, "n.shevchenko@example.com",
            {"Біологія", "Хімія"}),
    Teacher("Дмитро", "Бондаренко", 35, "d.bondarenko@example.com",
            {"Фізика", "Інформатика"}),
    Teacher("Олена", "Гриценко", 42, "o.grytsenko@example.com", {"Біологія"}),
]


if __name__ == "__main__":
    print_schedule(create_schedule(subjects, teachers))
