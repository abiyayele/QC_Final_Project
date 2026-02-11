import re
import numpy as np
import pandas as pd

RAW_PATH = "data/QC_BHdata_AGN.csv"
OUT_PATH = "data/QC_BHdata_AGN_clean.csv"


def first_float(x: str):
    """Extract the first float number from a string; return NaN if none."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x)
    m = re.search(r"[-+]?\d+(\.\d+)?", s)
    return float(m.group(0)) if m else np.nan


def parse_mbh_1e7(x: str):
    """
    Parse MBH values written like:
      '1.669 (+ 0.179/- 0.171) (10^7 Msun)'

    Returns:
      MBH in solar masses
      log10(MBH)
    """
    v = first_float(x)  # e.g. 1.669
    if np.isnan(v):
        return np.nan, np.nan

    mbh = v * 1e7  # table is in units of 10^7 Msun
    log_mbh = float(np.log10(mbh))
    return float(mbh), log_mbh


def main():
    # Read semicolon-separated table (robust to messy rows)
    df = pd.read_csv(
        RAW_PATH,
        sep=";",
        engine="python",
        header=None,
        on_bad_lines="skip",
    )

    # Rename columns based on table structure
    df = df.rename(
        columns={
            0: "object",
            1: "line",
            2: "tau_cent_days_text",
            3: "sigma_line_kms_text",
            4: "mbh_text",
        }
    )

    # Drop the first row (table description/header)
    df = df.iloc[1:].reset_index(drop=True)

    # Clean whitespace/newlines
    for c in df.columns:
        df[c] = (
            df[c]
            .astype(str)
            .str.replace("\n", " ", regex=False)
            .str.strip()
        )

    # Parse numeric features
    df["tau_cent_days"] = df["tau_cent_days_text"].apply(first_float)
    df["sigma_line_kms"] = df["sigma_line_kms_text"].apply(first_float)

    mbh_parsed = df["mbh_text"].apply(parse_mbh_1e7)
    df["MBH_Msun"] = [a for a, _ in mbh_parsed]
    df["log_MBH"] = [b for _, b in mbh_parsed]

    # Keep only ML-relevant columns
    clean = df[
        [
            "object",
            "line",
            "tau_cent_days",
            "sigma_line_kms",
            "MBH_Msun",
            "log_MBH",
        ]
    ].copy()

    # Drop invalid rows
    clean = clean.replace([np.inf, -np.inf], np.nan)
    clean = clean.dropna(
        subset=["tau_cent_days", "sigma_line_kms", "log_MBH"]
    ).reset_index(drop=True)

    # Save clean dataset
    clean.to_csv(OUT_PATH, index=False)

    print("Saved clean dataset:", OUT_PATH)
    print("Clean shape:", clean.shape)
    print(clean.head(10))


if __name__ == "__main__":
    main()
