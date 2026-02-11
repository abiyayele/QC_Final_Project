import json
import numpy as np

from data import load_clean_agn, split_and_scale
from baseline import train_poly_ridge, regression_metrics
from vqc_model import make_vqc_regressor


def eval_layers(n_layers: int):
    df = load_clean_agn()
    X = df[["tau_cent_days", "sigma_line_kms"]].values
    y = df["log_MBH"].values

    (X_train, y_train), (X_val, y_val), (X_test, y_test), _ = split_and_scale(X, y)

    base = train_poly_ridge(X_train, y_train, degree=2, alpha=1.0)
    base_train = base.predict(X_train)
    base_val = base.predict(X_val)
    base_test = base.predict(X_test)

    resid_train = y_train - base_train

    vqc = make_vqc_regressor(n_layers=n_layers, maxiter=300)
    vqc.fit(X_train, resid_train)

    corr_val = np.asarray(vqc.predict(X_val)).ravel()
    corr_test = np.asarray(vqc.predict(X_test)).ravel()

    pred_val = base_val + corr_val
    pred_test = base_test + corr_test

    return {
        "val": regression_metrics(y_val, pred_val),
        "test": regression_metrics(y_test, pred_test),
    }


def main():
    results = {}
    for n_layers in [2, 3]:
        r = eval_layers(n_layers)
        results[f"layers_{n_layers}"] = r
        print(f"layers={n_layers} VAL :", r["val"], "TEST:", r["test"])

    with open("results/qcardcorr_ablation.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Saved: results/qcardcorr_ablation.json")


if __name__ == "__main__":
    main()
