from evaluate import *

nb = ["nb0_", "nb1_", "nb2_", "nb3_"]


def check():
    run(
        {
            **cases,
            "likelihood": nb,
            "sat_likelihood": sat + nb,
            "sat_pair": sat + exact,
            "sat_basic": ["sat0", "sat1", "sat2"],
            "sat_weak": ["sat0"],
            "sat_abs": ["quad", "surprise"],
        }
    )


if __name__ == "__main__":
    check()
