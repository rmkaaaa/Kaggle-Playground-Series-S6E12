from broaden import *

if __name__ == "__main__":
    run(
        {
            "income": [],
            "exact": exact,
            "likelihood": nb,
            "values": vals,
            "shift": shift,
        },
        "alternatives.csv",
    )
