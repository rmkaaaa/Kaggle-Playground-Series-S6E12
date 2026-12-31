from candidates import *


def build():
    export(base, "control.csv")
    export(base + allcases["combined"], "submission_adjusted.csv")
    control = pd.read_csv("control.csv")
    adj = pd.read_csv("submission_adjusted.csv")
    print(control.attrition.describe(), adj.attrition.describe())
    print("MAE vs control", np.mean(abs(control.attrition - adj.attrition)))


if __name__ == "__main__":
    build()
