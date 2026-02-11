"""
Run a grid of QCardCorr correction architectures.

Evaluates:
- Linear
- Rational
- RationalLog
- PlaceValue±

Each in additive and multiplicative form.
"""

import json
import numpy as np
import pandas as pd

from data import split_and_scale
from baseline import train_poly_ridge, regression_metrics
from vqc_model import make_vqc_regressor
from correction import get_architecture_fns


DATA_PATH = "data/QC_BHdata_AGN_clean.csv"


def to_1d(x):
    """Convert input to a clean 1D float numpy array."""
    return np.asarray(x, dtype=float).ravel()


def main():
    # -------------------------
    # Load and prepare dataset
    # -------------------------
    df = pd.read_csv(DATA_PATH).dropna()
    print(f"Rows after dropna: {len(df)}")

    X = df[["tau_cent_days", "sigma_line_kms"]].values
    y = df["log_MBH"].values

    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = split_and_scale(X, y)

    # Ensure targets are 1D
    y_train = to_1d(y_train)
    y_val = to_1d(y_val)
    y_test = to_1d(y_test)

    # -------------------------
    # Train classical baseline
    # -------------------------
    base_model = train_poly_ridge(X_train, y_train, degree=2)

    base_train = to_1d(base_model.predict(X_train))
    base_val = to_1d(base_model.predict(X_val))
    base_test = to_1d(base_model.predict(X_test))

    print("\nBASELINE")
    print("  VAL :", regression_metrics(y_val, base_val))
    print("  TEST:", regression_metrics(y_test, base_test))

    # -------------------------
    # Train quantum correction
    # -------------------------
    # VQC learns residuals: y_true - y_base
    resid_train = to_1d(y_train - base_train)

    vqc = make_vqc_regressor(n_layers=3, maxiter=300)
    vqc.fit(X_train, resid_train)

    # Ensure corrections are 1D
    corr_val = to_1d(vqc.predict(X_val))
    corr_test = to_1d(vqc.predict(X_test))

    # -------------------------
    # Evaluate correction architectures
    # -------------------------
    results = {}
    arch_fns = get_architecture_fns()

    for name, fn in arch_fns.items():
        pred_val = to_1d(fn(base_val, corr_val))
        pred_test = to_1d(fn(base_test, corr_test))

        results[name] = {
            "VAL": regression_metrics(y_val, pred_val),
            "TEST": regression_metrics(y_test, pred_test),
        }

        print(f"\n{name}")
        print("  VAL :", results[name]["VAL"])
        print("  TEST:", results[name]["TEST"])

    # -------------------------
    # Save results
    # -------------------------
    with open("results/qcardcorr_arch_grid.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved: results/qcardcorr_arch_grid.json")


if __name__ == "__main__":
    main()
