# src/run_qcardcorr.py
# Hybrid baseline + VQC residual correction (QCardCorr-style) for the CLEAN AGN dataset.

import json
import numpy as np

from data import load_clean_agn, split_and_scale
from baseline import train_poly_ridge, regression_metrics
from vqc_model import make_vqc_regressor


def main():
    # Load CLEAN dataset
    df = load_clean_agn()

    # Features (2D) and target
    X = df[["tau_cent_days", "sigma_line_kms"]].values
    y = df["log_MBH"].values

    # Split + scale to [0, pi] for angle encoding
    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = split_and_scale(X, y)

    # ----- Classical baseline -----
    baseline = train_poly_ridge(X_train, y_train, degree=2, alpha=1.0)
    base_train = baseline.predict(X_train)
    base_val = baseline.predict(X_val)
    base_test = baseline.predict(X_test)

    # Residuals for QCardCorr correction target
    resid_train = y_train - base_train

    # ----- Quantum correction model -----
    vqc = make_vqc_regressor(n_layers=2, maxiter=300)
    vqc.fit(X_train, resid_train)

    corr_val = np.asarray(vqc.predict(X_val)).ravel()
    corr_test = np.asarray(vqc.predict(X_test)).ravel()

    # Final predictions (additive correction)
    pred_val = base_val + corr_val
    pred_test = base_test + corr_test

    # Metrics
    base_val_m = regression_metrics(y_val, base_val)
    base_test_m = regression_metrics(y_test, base_test)
    qc_val_m = regression_metrics(y_val, pred_val)
    qc_test_m = regression_metrics(y_test, pred_test)

    print("BASELINE  VAL:", base_val_m)
    print("BASELINE  TEST:", base_test_m)
    print("QCardCorr VAL:", qc_val_m)
    print("QCardCorr TEST:", qc_test_m)

    out = {
        "baseline_val": base_val_m,
        "baseline_test": base_test_m,
        "qcardcorr_val": qc_val_m,
        "qcardcorr_test": qc_test_m,
        "settings": {"n_layers": 2, "maxiter": 300, "correction": "additive"},
    }

    with open("results/qcardcorr_metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    # Save predictions for plotting
    np.savetxt(
        "results/qcardcorr_predictions.csv",
        np.column_stack([y_test, base_test, pred_test]),
        delimiter=",",
        header="y_true,baseline_pred,qcardcorr_pred",
        comments="",
    )

    print("Saved: results/qcardcorr_metrics.json")
    print("Saved: results/qcardcorr_predictions.csv")


if __name__ == "__main__":
    main()
