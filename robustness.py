from pool import *


def run():
    recipes = [
        ("aligned", 7, "none", 0.5),
        ("aligned", 7, "full", 0.05),
        ("aligned", 7, "full", 0.1),
        ("aligned", 7, "original", 0.5),
    ]
    for seed in [42, 1986, 781]:
        compare(recipes, f"splits_{seed}.csv", seed)


if __name__ == "__main__":
    run()
