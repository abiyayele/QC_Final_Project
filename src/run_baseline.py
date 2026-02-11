import json
from data import load_clean_agn, split_and_scale
from baseline import train_poly_ridge, regression_metrics


def main():
    # Load CLEAN dataset
    df = load_clean_agn()

    # Two physical features
    X = df[["tau_cent_days", "sigma_line_kms"]].values
    y = df["log_MBH"].values

    # Train / Val / Test split
    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = split_and_scale(X, y)

    # Classical baseline: Polynomial Ridge Regression
    model = train_poly_ridge(X_train, y_train, degree=2, alpha=1.0)

    # Predictions
    pred_val = model.predict(X_val)
    pred_test = model.predict(X_test)

    # Metrics
    m_val = regression_metrics(y_val, pred_val)
    m_test = regression_metrics(y_test, pred_test)

    print("BASELINE VAL :", m_val)
    print("BASELINE TEST:", m_test)

    # Save results
    with open("results/baseline_metrics.json", "w") as f:
        json.dump(
            {"baseline_val": m_val, "baseline_test": m_test},
            f,
            indent=2,
        )

    print("Saved: results/baseline_metrics.json")


if __name__ == "__main__":
    main()
