
from pathlib import Path
import ast

import numpy as np
import pandas as pd


# ============================================================
# 1. CAU HINH
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "split"
OUTPUT_DIR = ROOT / "preprocessed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    "light_stateless",
    "light_stateful",
    "heavy_stateless",
    "heavy_stateful",
]

# Cac cot phan loai theo cau truc dataset
CATEGORICAL_COLUMNS = {
    # Stateless
    "longest_word",
    "sld",

    # Stateful
    "rr_type",
    "distinct_ip",
    "unique_country",
    "unique_asn",
    "distinct_domains",
    "reverse_dns",
}

MISSING_CATEGORY = "__MISSING__"


# ============================================================
# 2. CHUYEN UNIQUE_TTL THANH GIA TRI TRUNG BINH
# ============================================================

def ttl_average(value):
    """Chuyen danh sach TTL thanh gia tri trung binh."""

    if value is None:
        return 0.0

    if isinstance(value, (int, float, np.number)):
        return float(value) if np.isfinite(value) else 0.0

    if pd.isna(value):
        return 0.0

    try:
        parsed = ast.literal_eval(str(value))

        if isinstance(parsed, (list, tuple, set)):
            numbers = []

            for item in parsed:
                try:
                    number = float(item)

                    if np.isfinite(number):
                        numbers.append(number)

                except (ValueError, TypeError):
                    continue

            return float(np.mean(numbers)) if numbers else 0.0

        number = float(parsed)

        return number if np.isfinite(number) else 0.0

    except (ValueError, SyntaxError, TypeError):
        return 0.0


# ============================================================
# 3. CHUAN HOA CAC GIA TRI PHAN LOAI
# ============================================================

def normalize_category(value):
    """
    Chuan hoa gia tri phan loai.

    Vi du:
    {'A', 'AAAA'} va {'AAAA', 'A'}
    se duoc xem la cung mot gia tri.
    """

    if value is None or pd.isna(value):
        return MISSING_CATEGORY

    text = str(value).strip()

    if not text:
        return MISSING_CATEGORY

    try:
        parsed = ast.literal_eval(text)

        if isinstance(parsed, (set, list, tuple)):
            items = sorted(
                [str(item) for item in parsed]
            )

            return repr(items)

        if isinstance(parsed, dict):
            items = sorted(
                (str(k), str(v))
                for k, v in parsed.items()
            )

            return repr(items)

    except (ValueError, SyntaxError, TypeError):
        pass

    return text


# ============================================================
# 4. TIEN XU LY DU LIEU
# ============================================================

def preprocess(train_df, test_df):

    train = train_df.copy()
    test = test_df.copy()

    # --------------------------------------------------------
    # 4.1. Kiem tra cau truc
    # --------------------------------------------------------

    if "label" not in train.columns:
        raise ValueError("Train khong co cot label.")

    if "label" not in test.columns:
        raise ValueError("Test khong co cot label.")

    if set(train.columns) != set(test.columns):
        raise ValueError(
            "Train va Test khong co cung tap cot."
        )

    # Dua Test ve cung thu tu cot voi Train
    test = test[train.columns]

    # --------------------------------------------------------
    # 4.2. Loai bo timestamp
    # --------------------------------------------------------

    train = train.drop(
        columns=["timestamp"],
        errors="ignore"
    )

    test = test.drop(
        columns=["timestamp"],
        errors="ignore"
    )

    # --------------------------------------------------------
    # 4.3. Xu ly unique_ttl
    # --------------------------------------------------------

    if "unique_ttl" in train.columns:

        train["unique_ttl"] = train["unique_ttl"].map(
            ttl_average
        )

        test["unique_ttl"] = test["unique_ttl"].map(
            ttl_average
        )

    # --------------------------------------------------------
    # 4.4. Xu ly tung dac trung
    # --------------------------------------------------------

    feature_columns = [
        col for col in train.columns
        if col != "label"
    ]

    for col in feature_columns:

        # Cac cot phan loai duoc chi dinh ro rang
        if col in CATEGORICAL_COLUMNS:

            train_values = (
                train[col].map(normalize_category)
            )

            test_values = (
                test[col].map(normalize_category)
            )

            # Chi hoc bang ma tu Train
            categories = sorted(
                train_values.unique()
            )

            mapping = {
                category: index
                for index, category in enumerate(categories)
            }

            train[col] = (
                train_values.map(mapping).astype("int64")
            )

            # Gia tri chua xuat hien trong Train = -1
            test[col] = (
                test_values.map(mapping)
                .fillna(-1)
                .astype("int64")
            )

        else:

            # Cac cot con lai phai la du lieu so
            train_numeric = pd.to_numeric(
                train[col],
                errors="coerce"
            )

            test_numeric = pd.to_numeric(
                test[col],
                errors="coerce"
            )

            # Khong am tham chuyen chuoi khong hop le thanh 0
            invalid_train = (
                train[col].notna()
                & train_numeric.isna()
            )

            invalid_test = (
                test[col].notna()
                & test_numeric.isna()
            )

            if invalid_train.any() or invalid_test.any():

                raise ValueError(
                    f"Cot '{col}' co gia tri khong phai so "
                    "nhung khong nam trong danh sach cot phan loai. "
                    f"Vi du Train: "
                    f"{train.loc[invalid_train, col].head(3).tolist()}; "
                    f"Test: "
                    f"{test.loc[invalid_test, col].head(3).tolist()}"
                )

            train[col] = train_numeric.fillna(0)
            test[col] = test_numeric.fillna(0)

    # --------------------------------------------------------
    # 4.5. Kiem tra nhan
    # --------------------------------------------------------

    train["label"] = pd.to_numeric(
        train["label"],
        errors="raise"
    ).astype("int64")

    test["label"] = pd.to_numeric(
        test["label"],
        errors="raise"
    ).astype("int64")

    valid_labels = {0, 1}

    if not set(train["label"].unique()).issubset(valid_labels):
        raise ValueError("Nhan Train phai la 0 hoac 1.")

    if not set(test["label"].unique()).issubset(valid_labels):
        raise ValueError("Nhan Test phai la 0 hoac 1.")

    return train, test


# ============================================================
# 5. CHAY TIEN XU LY
# ============================================================

def main():

    for name in DATASETS:

        train_path = INPUT_DIR / f"{name}_train.csv"
        test_path = INPUT_DIR / f"{name}_test.csv"

        if not train_path.exists():
            raise FileNotFoundError(train_path)

        if not test_path.exists():
            raise FileNotFoundError(test_path)

        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        train, test = preprocess(
            train_df,
            test_df
        )

        # Kiem tra ket qua
        assert train.columns.tolist() == test.columns.tolist()
        assert not train.isna().any().any()
        assert not test.isna().any().any()

        # Luu ket qua
        train.to_csv(
            OUTPUT_DIR / f"{name}_train.csv",
            index=False
        )

        test.to_csv(
            OUTPUT_DIR / f"{name}_test.csv",
            index=False
        )

        print(f"\n{'=' * 50}")
        print(name)

        print(f"Train: {train.shape}")
        print(f"Test:  {test.shape}")

        print(
            "Train labels:",
            train["label"].value_counts().to_dict()
        )

        print(
            "Test labels:",
            test["label"].value_counts().to_dict()
        )

        print(
            "Missing Train:",
            train.isna().sum().sum()
        )

        print(
            "Missing Test:",
            test.isna().sum().sum()
        )

        print("Preprocessing: SUCCESS")


if __name__ == "__main__":
    main()
