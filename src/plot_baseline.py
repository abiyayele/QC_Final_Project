import matplotlib.pyplot as plt
from data import load_mbh_csv, split_and_scale
from baseline import train_poly_ridge

def main():
    X, y, df = load_mbh_csv("data/mbh.csv")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler = split_and_scale(X, y)

    model = train_poly_ridge(X_train, y_train, degree=3, alpha=1.0)
    pred = model.predict(X_test)

    plt.figure()
    plt.scatter(y_test, pred)
    plt.xlabel("True log M_BH")
    plt.ylabel("Predicted log M_BH")
    plt.title("Baseline parity plot (PolyRidge)")
    plt.savefig("results/baseline_parity.png", dpi=200)
    print("Saved: results/baseline_parity.png")

if __name__ == "__main__":
    main()
