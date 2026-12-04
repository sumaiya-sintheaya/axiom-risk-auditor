import numpy as np


def expected_shortfall(returns):
    losses = -10000 * returns
    tail_count = len(losses) // 100

    return np.mean(np.sort(losses)[-tail_count:])


print("--- STATISTICAL RELIABILITY TEST ---")

for n in [5000, 20000, 100000]:
    differences = []

    for seed in range(10):
        rng = np.random.default_rng(seed)

        normal = rng.normal(0.0003, 0.01, size=n)

        student_t = 0.0003 + 0.01 * np.sqrt(3 / 5) * rng.standard_t(5, size=n)

        normal_es = expected_shortfall(normal)
        t_es = expected_shortfall(student_t)

        difference = ((t_es - normal_es) / normal_es) * 100

        differences.append(difference)

    print(f"\nSimulations: {n:,}")
    print(f"Average difference: {np.mean(differences):.2f}%")
    print(f"Standard deviation: {np.std(differences, ddof=1):.2f}")
