import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def load_clean_agn(path="data/QC_BHdata_AGN_clean.csv"):
    """
    Load the cleaned AGN dataset (one row per object/line entry).
    Expected columns:
      object, line, tau_cent_days, sigma_line_kms, MBH_Msun, log_MBH
    """
    df = pd.read_csv(path)

    # Ensure numeric
    df["tau_cent_days"] = pd.to_numeric(df["tau_cent_days"], errors="coerce")
    df["sigma_line_kms"] = pd.to_numeric(df["sigma_line_kms"], errors="coerce")
    df["log_MBH"] = pd.to_numeric(df["log_MBH"], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["tau_cent_days", "sigma_line_kms", "log_MBH"]
    ).reset_index(drop=True)

    return df


def split_and_scale(
    X,
    y,
    test_size=0.15,
    val_size=0.15,
    random_state=42,
):
    """
    Split into train/val/test and scale X to [0, pi] for angle encoding.
    Returns:
      (X_train, y_train), (X_val, y_val), (X_test, y_test), scaler
    """
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    val_fraction = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction, random_state=random_state
    )

    scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    return (X_train_s, y_train), (X_val_s, y_val), (X_test_s, y_test), scaler
