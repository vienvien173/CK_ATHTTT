
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# =========================
# CONFIGURATION
# =========================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "preprocessed"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
SVM_TRAIN_SAMPLE = 20000

SCENARIOS = [
    ("light", "stateless"),
    ("heavy", "stateless"),
    ("light", "stateful"),
    ("heavy", "stateful"),
]

MODEL_ORDER = ["GNB", "RF", "MLP", "SVM", "LR"]


# =========================
# BUILD MODELS
# =========================

def build_models():
    return {
        "GNB": GaussianNB(),

        "RF": RandomForestClassifier(
            n_estimators=100,
            n_jobs=-1,
            random_state=SEED,
        ),

        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=100,
                random_state=SEED,
            ),
        ),

        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                random_state=SEED,
            ),
        ),

        "LR": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=SEED,
            ),
        ),
    }


# =========================
# LOAD AND VALIDATE DATA
# =========================

def load_data(name):
    train_path = DATA / f"{name}_train.csv"
    test_path = DATA / f"{name}_test.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"Khong tim thay: {train_path}")

    if not test_path.exists():
        raise FileNotFoundError(f"Khong tim thay: {test_path}")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if "label" not in train.columns or "label" not in test.columns:
        raise ValueError(f"{name}: Khong tim thay cot label.")

    X_tr = train.drop(columns=["label"])
    y_tr = train["label"].astype(int)

    X_te = test.drop(columns=["label"])
    y_te = test["label"].astype(int)

    if X_tr.empty or X_te.empty:
        raise ValueError(f"{name}: Train hoac Test rong.")

    if X_tr.columns.duplicated().any():
        raise ValueError(f"{name}: Train co cot bi trung.")

    if X_te.columns.duplicated().any():
        raise ValueError(f"{name}: Test co cot bi trung.")

    # Dam bao Train va Test co cung tap cot
    if set(X_tr.columns) != set(X_te.columns):
        raise ValueError(f"{name}: Cot Train va Test khong khop.")

    # Dua cot Test ve dung thu tu cua Train
    X_te = X_te[X_tr.columns]

    # Kiem tra nhan
    if set(y_tr.unique()) != {0, 1}:
        raise ValueError(f"{name}: Train phai co ca hai nhan 0 va 1.")

    if set(y_te.unique()) != {0, 1}:
        raise ValueError(f"{name}: Test phai co ca hai nhan 0 va 1.")

    # Kiem tra du lieu so va gia tri hop le
    X_tr = X_tr.apply(pd.to_numeric, errors="raise")
    X_te = X_te.apply(pd.to_numeric, errors="raise")

    if not np.isfinite(X_tr.to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: Train co NaN hoac gia tri vo han.")

    if not np.isfinite(X_te.to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: Test co NaN hoac gia tri vo han.")

    return X_tr, y_tr, X_te, y_te


# =========================
# SVM TRAINING SUBSAMPLE
# =========================

def get_training_data(model_name, X_tr, y_tr):
    if model_name != "SVM" or len(X_tr) <= SVM_TRAIN_SAMPLE:
        return X_tr, y_tr, ""

    # Lay dung 20.000 mau, giu ty le hai nhan
    indices = np.arange(len(y_tr))

    selected, _ = train_test_split(
        indices,
        train_size=SVM_TRAIN_SAMPLE,
        random_state=SEED,
        stratify=y_tr,
    )

    X_sample = X_tr.iloc[selected]
    y_sample = y_tr.iloc[selected]

    note = f"Subsample {len(X_sample):,}/{len(X_tr):,} train samples"

    return X_sample, y_sample, note


# =========================
# EVALUATION
# =========================

def evaluate_model(model, X_tr, y_tr, X_te, y_te):
    start = time.time()

    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)

    elapsed = time.time() - start

    # Confusion matrix:
    # TN: Benign du doan dung
    # FP: Benign bi du doan nham thanh Attack
    # FN: Attack bi du doan nham thanh Benign
    # TP: Attack du doan dung
    tn, fp, fn, tp = confusion_matrix(
        y_te,
        pred,
        labels=[0, 1],
    ).ravel()

    precision = precision_score(
        y_te, pred, pos_label=1, zero_division=0
    )

    recall = recall_score(
        y_te, pred, pos_label=1, zero_division=0
    )

    f1 = f1_score(
        y_te, pred, pos_label=1, zero_division=0
    )

    accuracy = accuracy_score(y_te, pred)

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    return {
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
        "accuracy": accuracy * 100,
        "fpr": fpr * 100,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "seconds": round(elapsed, 1),
    }


# =========================
# MAIN
# =========================

def main():
    rows = []

    for attack_type, feature_type in SCENARIOS:
        name = f"{attack_type}_{feature_type}"

        X_tr, y_tr, X_te, y_te = load_data(name)

        print(f"\n{'=' * 65}")
        print(f"DATASET: {name}")
        print(f"Train: {X_tr.shape} | Test: {X_te.shape}")
        print(
            f"Train labels: {y_tr.value_counts().sort_index().to_dict()}"
        )
        print(
            f"Test labels : {y_te.value_counts().sort_index().to_dict()}"
        )
        print(f"{'=' * 65}")

        for model_name, model in build_models().items():
            X_fit, y_fit, note = get_training_data(
                model_name, X_tr, y_tr
            )

            metrics = evaluate_model(
                model,
                X_fit,
                y_fit,
                X_te,
                y_te,
            )

            result = {
                "scenario": attack_type,
                "features": feature_type,
                "model": model_name,
                "train_samples": len(X_fit),
                "test_samples": len(X_te),
                **metrics,
                "note": note,
            }

            rows.append(result)

            print(
                f"{model_name:4s} "
                f"P={metrics['precision']:6.2f}% "
                f"R={metrics['recall']:6.2f}% "
                f"F1={metrics['f1']:6.2f}% "
                f"Acc={metrics['accuracy']:6.2f}% "
                f"FPR={metrics['fpr']:6.2f}% "
                f"FP={metrics['FP']:,} "
                f"FN={metrics['FN']:,} "
                f"({metrics['seconds']:.1f}s) "
                f"{note}",
                flush=True,
            )

    # =========================
    # SAVE CSV
    # =========================

    df = pd.DataFrame(rows).round(2)

    df.to_csv(
        OUT / "results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # =========================
    # SAVE MARKDOWN
    # =========================

    lines = [
        "# Standalone Classification Results",
        "",
        "Metrics are reported in percentage (%), except confusion matrix counts and execution time.",
        "",
        "**Positive class:** Attack (label = 1).",
        "",
        "**FPR:** FP / (FP + TN) x 100.",
        "",
        "**SVM:** Uses at most 20,000 training samples when the training set is larger.",
        "",
    ]

    for feature_type in ("stateless", "stateful"):
        lines.append(f"## {feature_type.capitalize()} features")
        lines.append("")

        lines.append(
            "| Scenario | Model | Precision | Recall | F1 | Accuracy | FPR | TP | TN | FP | FN |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )

        sub = df[df["features"] == feature_type]

        for attack_type in ("light", "heavy"):
            for model_name in MODEL_ORDER:
                matched = sub[
                    (sub["scenario"] == attack_type)
                    & (sub["model"] == model_name)
                ]

                if matched.empty:
                    continue

                r = matched.iloc[0]

                lines.append(
                    f"| {attack_type.capitalize()} "
                    f"| {model_name} "
                    f"| {r['precision']:.2f} "
                    f"| {r['recall']:.2f} "
                    f"| {r['f1']:.2f} "
                    f"| {r['accuracy']:.2f} "
                    f"| {r['fpr']:.2f} "
                    f"| {int(r['TP'])} "
                    f"| {int(r['TN'])} "
                    f"| {int(r['FP'])} "
                    f"| {int(r['FN'])} |"
                )

            lines.append("")

    (OUT / "results.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("HOAN THANH HUAN LUYEN VA DANH GIA")
    print(f"CSV     : {OUT / 'results.csv'}")
    print(f"Markdown: {OUT / 'results.md'}")
    print("=" * 65)


if __name__ == "__main__":
    main()
