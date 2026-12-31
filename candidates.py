from broaden import *

curves = [f"curve{j}_" for j in range(3)]
tails = [f"tail{j}_" for j in range(3)]
post = [f"posterior{j}_" for j in range(3)]
allcases = {
    "income": [],
    "sat": sat,
    "curves": curves,
    "tails": curves + tails,
    "posterior": post,
    "combined": curves + tails + post + sat + ["odds"],
    "compact": curves + post + ["odds"],
    "with_skew": sat + ["skewness", "odds"],
}
if __name__ == "__main__":
    run(allcases, "choices.csv")
