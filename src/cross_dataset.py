
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# 1. Load original dataset
train = pd.read_csv(
    ROOT / "preprocessed/light_stateless_train.csv"
)

test = pd.read_csv(
    ROOT / "preprocessed/light_stateless_test.csv"
)

# 2. Load external dataset
external = pd.read_csv(
    ROOT / "dataset/external/dataset_DNS_exfiltration.csv"
)

# 3. Map common features
features = ["len", "entropy", "labels", "numeric"]

external["len"] = external["dns_query_length"]
external["entropy"] = external["dns_query_entropy"]
external["labels"] = external["dns_subdomain_count"]

external["numeric"] = np.rint(
    external["dns_numerical_ratio"]
    * external["dns_query_length"]
)

# Remove invalid rows
train = train.dropna(subset=features + ["label"])
test = test.dropna(subset=features + ["label"])
external = external.dropna(subset=features + ["label"])

X_train = train[features]
y_train = train["label"].astype(int)

print("Training samples:", len(train))
print("Original test samples:", len(test))
print("External test samples:", len(external))
print("Common features:", features)

# 4. Train on original dataset only
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

results = []

# 5. Evaluate
def evaluate(name, data):
    X = data[features]
    y = data["label"].astype(int)

    pred = model.predict(X)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    result = {
        "dataset": name,
        "samples": len(data),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "recall": recall_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "fpr": fp / (fp + tn) if fp + tn else 0,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    }

    results.append(result)

    print("\n", name)
    for key, value in result.items():
        print(f"{key}: {value}")

# Same model, different test datasets
evaluate("Original_CIC_2021", test)
evaluate("External_Mendeley", external)

# 6. Save results
df = pd.DataFrame(results)

df.to_csv(
    OUT / "cross_dataset_results.csv",
    index=False
)

joblib.dump(
    model,
    OUT / "cross_dataset_rf.joblib"
)

print("\nFINAL RESULTS")
print(df.to_string(index=False))
print("\nDONE!")
