import pandas as pd
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("results/qcardcorr_predictions.csv")
    y = df["y_true"].values
    y_base = df["baseline_pred"].values
    y_qc = df["qcardcorr_pred"].values

    # Baseline parity
    plt.figure()
    plt.scatter(y, y_base)
    mn = min(y.min(), y_base.min())
    mx = max(y.max(), y_base.max())
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("True log(MBH)")
    plt.ylabel("Baseline prediction")
    plt.title("Baseline parity plot")
    plt.tight_layout()
    plt.savefig("results/baseline_parity.png", dpi=200)
    plt.close()

    # QCardCorr parity
    plt.figure()
    plt.scatter(y, y_qc)
    mn = min(y.min(), y_qc.min())
    mx = max(y.max(), y_qc.max())
    plt.plot([mn, mx], [mn, mx])
    plt.xlabel("True log(MBH)")
    plt.ylabel("QCardCorr prediction")
    plt.title("QCardCorr parity plot")
    plt.tight_layout()
    plt.savefig("results/qcardcorr_parity.png", dpi=200)
    plt.close()

    print("Saved: results/baseline_parity.png")
    print("Saved: results/qcardcorr_parity.png")

if __name__ == "__main__":
    main()
