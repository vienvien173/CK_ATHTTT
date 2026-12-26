
from pathlib import Path
import pandas as pd
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "preprocessed"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

SEED = 42

# Su dung tap du lieu nho de tiet kiem thoi gian
SCENARIO = "light_stateful"

train = pd.read_csv(DATA / f"{SCENARIO}_train.csv")
test = pd.read_csv(DATA / f"{SCENARIO}_test.csv")

X_train = train.drop(columns=["label"])
y_train = train["label"].astype(int)

X_test = test[X_train.columns]
y_test = test["label"].astype(int)

results = []

def evaluate(name, model, elapsed):
    pred = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test, pred, labels=[0, 1]
    ).ravel()

    result = {
        "model": name,
        "scenario": SCENARIO,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(
            y_test, pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, pred, zero_division=0
        ),
        "f1": f1_score(
            y_test, pred, zero_division=0
        ),
        "fpr": fp / (fp + tn) if fp + tn else 0,
        "training_time": elapsed,
        "parameters": str(model.get_params())
    }

    results.append(result)

    print("\n", name)
    for key in ["accuracy", "precision", "recall", "f1", "fpr"]:
        print(f"{key}: {result[key]:.4f}")


# 1. Baseline Random Forest
print("Training baseline...", flush=True)

start = time.time()

baseline = RandomForestClassifier(
    n_estimators=100,
    random_state=SEED,
    n_jobs=-1
)

baseline.fit(X_train, y_train)

evaluate("RF_Baseline", baseline, time.time() - start)


# 2. Fine-tuning
print("\nFine-tuning Random Forest...", flush=True)

param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [10, None],
    "min_samples_leaf": [1, 5]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)

search = GridSearchCV(
    estimator=RandomForestClassifier(
        random_state=SEED,
        n_jobs=-1
    ),
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=1,
    verbose=2
)

start = time.time()

search.fit(X_train, y_train)

print("\nBest parameters:", search.best_params_)
print("Best CV F1:", search.best_score_)

evaluate(
    "RF_FineTuned",
    search.best_estimator_,
    time.time() - start
)

# 3. Save results
df = pd.DataFrame(results)

df.to_csv(
    OUT / "fine_tuning_results.csv",
    index=False
)

pd.DataFrame(search.cv_results_).to_csv(
    OUT / "fine_tuning_cv.csv",
    index=False
)

print("\nFINAL RESULTS")
print(df.drop(columns=["parameters"]).to_string(index=False))
print("\nDONE!")
