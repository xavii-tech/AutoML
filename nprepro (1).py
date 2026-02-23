import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os
import numpy as np
import random
import re


# ==================================================
# 🔹 AUTO DETECT NUMERIC TEXT COLUMNS
# ==================================================
def detect_and_convert_numeric_text(df, threshold=0.7):
    """
    Detect object columns that contain numeric patterns
    and convert them into numeric columns.
    """
    object_cols = df.select_dtypes(include=["object"]).columns

    for col in object_cols:
        extracted = df[col].astype(str).str.extract(r'(\d+\.?\d*)')

        numeric_ratio = extracted.notnull().sum()[0] / len(df)

        if numeric_ratio > threshold:
            print(f"🔄 Converting '{col}' to numeric (detected numeric text)")
            df[col] = extracted[0].astype(float)

    return df


# ==================================================
# 🔹 SMART NUMERIC IMPUTATION (10% Sampling)
# ==================================================
def choose_best_imputation(df, col, sample_fraction=0.1):

    if not pd.api.types.is_numeric_dtype(df[col]):
        return None

    non_null_values = df[col].dropna()
    total_non_null = len(non_null_values)

    if total_non_null == 0:
        return "mean"

    # 🔥 Use 10% of available data (minimum 10 rows)
    sample_size = max(10, int(total_non_null * sample_fraction))

    if total_non_null < sample_size:
        sample_size = total_non_null

    random.seed(42)

    sample_indices = random.sample(list(non_null_values.index), sample_size)
    original_values = df.loc[sample_indices, col].copy()

    mean_value = df[col].mean()
    median_value = df[col].median()

    # Temporarily hide selected values
    df.loc[sample_indices, col] = np.nan

    mean_imputed = df[col].fillna(mean_value).loc[sample_indices]
    mean_error = np.mean(np.abs(mean_imputed - original_values))

    median_imputed = df[col].fillna(median_value).loc[sample_indices]
    median_error = np.mean(np.abs(median_imputed - original_values))

    # Restore original values
    df.loc[sample_indices, col] = original_values

    return "mean" if mean_error < median_error else "median"


# ==================================================
# 🔹 OUTLIER METHODS
# ==================================================
def remove_outliers_iqr(df):

    print("\n🔎 Removing outliers using IQR...")
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    initial_rows = len(df)

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df = df[(df[col] >= lower) & (df[col] <= upper)]

    print(f"Rows before: {initial_rows}")
    print(f"Rows after : {len(df)}")
    return df


def remove_outliers_zscore(df, threshold=3):

    print("\n🔎 Removing outliers using Z-Score...")
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    initial_rows = len(df)

    for col in numeric_cols:
        mean = df[col].mean()
        std = df[col].std()

        if std == 0:
            continue

        z_scores = (df[col] - mean) / std
        df = df[np.abs(z_scores) <= threshold]

    print(f"Rows before: {initial_rows}")
    print(f"Rows after : {len(df)}")
    return df


# ==================================================
# 🔹 MAIN FUNCTION
# ==================================================
def label_encode_large_dataset(
    input_csv,
    output_csv=None,
    encoder_dir=None,
    cat_threshold=0.15,
    outlier_method="none"
):

    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"File not found: {input_csv}")

    print("📥 Loading dataset...")
    df = pd.read_csv(input_csv)
    print(f"Dataset shape: {df.shape}")

    # 🔥 STEP 1: Detect numeric text columns
    df = detect_and_convert_numeric_text(df)

    base_name = os.path.splitext(os.path.basename(input_csv))[0]

    if output_csv is None:
        output_csv = f"{base_name}_processed.csv"

    if encoder_dir is None:
        encoder_dir = f"{base_name}_encoders"

    os.makedirs(encoder_dir, exist_ok=True)

    # 🔥 Recalculate column types AFTER conversion
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # ================= SMART IMPUTATION =================
    print("\n🔍 Performing Smart Imputation...")

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            method = choose_best_imputation(df, col)
            fill_value = df[col].mean() if method == "mean" else df[col].median()
            df[col].fillna(fill_value, inplace=True)
            print(f"✔ {col} → {method.upper()} imputation")

    for col in categorical_cols:
        missing_ratio = df[col].isnull().mean()

        if missing_ratio > 0:
            if missing_ratio < cat_threshold:
                df[col].fillna(df[col].mode()[0], inplace=True)
                print(f"✔ {col} → MODE imputation")
            else:
                df[col].fillna("Missing", inplace=True)
                print(f"✔ {col} → 'Missing' category created")

    # ================= OUTLIER REMOVAL =================
    if outlier_method.lower() == "iqr":
        df = remove_outliers_iqr(df)

    elif outlier_method.lower() == "zscore":
        df = remove_outliers_zscore(df)

    elif outlier_method.lower() == "none":
        print("\n🚫 No Outlier Removal Applied")

    else:
        print("\n⚠ Invalid outlier method. Skipping...")

    # ================= ENCODING =================
    print("\n🔤 Encoding categorical columns...")

    for col in categorical_cols:
        df[col] = df[col].astype(str)
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

        with open(os.path.join(encoder_dir, f"{col}_encoder.pkl"), "wb") as f:
            pickle.dump(le, f)

    # ================= SCALING =================
    print("\n📊 Applying Min-Max Scaling (All Numeric Columns)...")

    if len(numeric_cols) > 0:
        scaler = MinMaxScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

        with open(os.path.join(encoder_dir, "minmax_scaler.pkl"), "wb") as f:
            pickle.dump(scaler, f)

    df.to_csv(output_csv, index=False)

    print("\n✅ Preprocessing Completed Successfully!")
    print(f"📁 Processed File: {output_csv}")

    return output_csv
