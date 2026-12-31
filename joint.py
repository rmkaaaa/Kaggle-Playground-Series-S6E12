from prepare import *
from itertools import combinations
import time


def train():
    f, y = load_all()
    cols = [
        "burnout_score",
        "engagement_score",
        "work_life_balance_score",
        "perceived_ai_job_risk",
        "manager_support_score",
        "overtime_hours_per_week",
        "years_at_company",
        "years_since_promotion",
        "total_working_years",
        "salary_hike_pct",
        "monthly_income",
        "age",
        "commute_minutes",
        "job_level",
        "job_role",
        "marital_status",
        "department",
        "stock_option_level",
        "work_mode",
        "performance_rating",
        "num_prior_companies",
    ]

    def code(s):
        return pd.factorize(s)[0].astype("int32")

    coarse = [
        code(
            f[c]
            if f[c].dtype.kind == "O"
            else np.floor(
                f[c]
                / {"monthly_income": 700, "age": 5, "commute_minutes": 10}.get(c, 1)
            )
        )
        for c in cols
    ]
    exact = [code(f[c]) for c in f if c != "monthly_income"]
    wages = code(f.monthly_income)
    for i, (a, b) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=1986).split(y, y)
    ):
        src = CACHE / f"add{i}.npz"
        for _ in range(400):
            if src.exists():
                break
            time.sleep(2)
        model = np.load(src)
        assert np.array_equal(a, model["idx"])
        p = model["fitted"]
        g = y[a] - p
        h = p * (1 - p)
        q = np.r_[b, len(y) : len(f)]

        def write(k, d):
            pred = expit(d)
            save(k, i, b, pred[: len(b)], pred[len(b) :])

        ix = wages[a]
        info = np.bincount(ix, h, minlength=wages.max() + 1)[wages[q]]
        d = model["delta"][q]
        for name, r in [("contrast", 70), ("soft", 12), ("strong", 300)]:
            write(name, d * (info + 70) / (info + r))
        for nm, codes, regs in [
            ("pairs", coarse, [300, 5000]),
            ("exact", exact, [20, 300, 4000]),
        ]:
            est = np.zeros((len(q), len(regs)))
            counts = np.zeros(len(q))
            for left, right in combinations(codes, 2):
                key = left * (1 + right.max()) + right
                ix = key[a]
                n = key.max() + 1
                total = np.bincount(ix, g, minlength=n)
                inf = np.bincount(ix, h, minlength=n)
                for j, r in enumerate(regs):
                    est[:, j] += (total / (r + inf))[key[q]]
                if nm == "exact":
                    counts += np.log1p(np.bincount(ix, minlength=n))[key[q]]
            for j in range(len(regs)):
                write(nm + str(j) + "_", est[:, j] / (1 if nm == "pairs" else 10))
            if nm == "exact":
                write("density", counts / 500)
        print(i, flush=True)


if __name__ == "__main__":
    train()
