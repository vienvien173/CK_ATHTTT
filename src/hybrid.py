
from pathlib import Path
import sys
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


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))
from preprocess_data import preprocess

SEED = 42

TAU = 100
DELTA = 0.4
LOW = 0.4
HIGH = 0.7

TRAIN_FRAC = 0.70
SVM_SAMPLE = 20000

DATASET = ROOT / "dataset"
COMMON = DATASET / "Benign" / "Benign"

OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = {
    "light": [
        (DATASET / "Attacks light" / "Attacks", 1),
        (DATASET / "Attacks light" / "Benign", 0),
        (COMMON, 0),
    ],
    "heavy": [
        (DATASET / "Attacks heavy" / "Attacks", 1),
        (DATASET / "Attacks heavy" / "Benign", 0),
        (COMMON, 0),
    ],
}

MODEL_NAMES = ["GNB", "RF", "MLP", "SVM", "LR"]


# =====================================================
# FILE PAIRING
# =====================================================

def key_of(path):
    parts = path.name.split("_features-", 1)

    if len(parts) != 2:
        raise ValueError(f"Ten file khong dung dinh dang: {path.name}")

    return parts[1].lstrip("_")


def collect_files(folder, prefix):
    files = {}

    for path in folder.rglob(f"{prefix}_features-*.csv"):
        key = key_of(path)

        if key in files:
            raise ValueError(
                f"Trung key '{key}' trong thu muc {folder}"
            )

        files[key] = path

    return files


def load_pairs(scenario):
    """
    Moi cap gom:
    key, label, stateless_df, stateful_df

    Moi cap tuong ung voi mot file capture.
    """

    pairs = []

    for folder, label in GROUPS[scenario]:
        if not folder.exists():
            raise FileNotFoundError(f"Khong tim thay thu muc: {folder}")

        sl_files = collect_files(folder, "stateless")
        sf_files = collect_files(folder, "stateful")

        missing_sf = set(sl_files) - set(sf_files)
        missing_sl = set(sf_files) - set(sl_files)

        if missing_sf or missing_sl:
            raise ValueError(
                f"Loi ghep cap file trong {folder}\n"
                f"Thieu Stateful: {sorted(missing_sf)[:5]}\n"
                f"Thieu Stateless: {sorted(missing_sl)[:5]}"
            )

        for key in sorted(sl_files):
            a = pd.read_csv(sl_files[key])
            b = pd.read_csv(sf_files[key])

            if "timestamp" not in a.columns:
                raise ValueError(
                    f"Stateless file khong co timestamp: {sl_files[key]}"
                )

            a["timestamp"] = pd.to_datetime(
                a["timestamp"],
                format="ISO8601",
                errors="raise",
            )

            a = a.sort_values(
                "timestamp",
                kind="stable",
            ).reset_index(drop=True)

            a["label"] = label
            b["label"] = label

            if a.empty or b.empty:
                raise ValueError(f"File rong: {key}")

            pairs.append(
                (
                    key,
                    label,
                    a,
                    b.reset_index(drop=True),
                )
            )

    if not pairs:
        raise ValueError(f"Khong tim thay cap file cho {scenario}")

    print(f"So cap file {scenario}: {len(pairs)}")

    return pairs


# =====================================================
# TRAINING DATA BALANCING
# =====================================================

def balance_train(df):
    attack = df[df["label"] == 1]
    benign = df[df["label"] == 0]

    if attack.empty or benign.empty:
        raise ValueError("Du lieu Train phai co ca Attack va Benign.")

    # Benign = 1.5 * Attack -> Attack chiem 40%
    target_benign = round(len(attack) * 1.5)

    benign = benign.sample(
        n=min(len(benign), target_benign),
        random_state=SEED,
    )

    result = pd.concat(
        [attack, benign],
        ignore_index=True,
    )

    return result.sample(
        frac=1,
        random_state=SEED,
    ).reset_index(drop=True)


# =====================================================
# BUILD TRAIN / TEST / WINDOWS
# =====================================================

def build(scenario):
    pairs = load_pairs(scenario)

    sl_train_parts = []
    sf_train_parts = []

    sl_test_parts = []
    sf_test_parts = []

    windows = []

    n_sl = 0
    n_sf = 0

    for key, label, a, b in pairs:

        # Chia theo tung file capture, giu thu tu thoi gian
        cut_sl = int(len(a) * TRAIN_FRAC)
        cut_sf = int(len(b) * TRAIN_FRAC)

        if cut_sl <= 0 or cut_sf <= 0:
            raise ValueError(f"Khong du du lieu Train cho file {key}")

        sl_train_parts.append(a.iloc[:cut_sl])
        sf_train_parts.append(b.iloc[:cut_sf])

        sl_test = a.iloc[cut_sl:].reset_index(drop=True)
        sf_test = b.iloc[cut_sf:].reset_index(drop=True)

        n = len(sl_test)
        m = len(sf_test)

        if m == 0:
            raise ValueError(f"Khong co du lieu Stateful Test: {key}")

        # Tao cua so Stateless khong chong lan
        num_windows = n // TAU

        for i in range(num_windows):

            a0 = n_sl + i * TAU
            a1 = a0 + TAU

            # Anh xa theo ty le so dong Stateless / Stateful.
            # Day la phep anh xa xap xi, khong phai ghep theo packet ID.
            lo = i * TAU / n
            hi = (i + 1) * TAU / n

            b0 = int(lo * m)
            b1 = int(np.ceil(hi * m))

            b0 = min(b0, m - 1)
            b1 = min(max(b1, b0 + 1), m)

            if b1 <= b0:
                continue

            windows.append({
                "key": key,
                "label": label,
                "a0": a0,
                "a1": a1,
                "b0": n_sf + b0,
                "b1": n_sf + b1,
            })

        sl_test_parts.append(sl_test)
        sf_test_parts.append(sf_test)

        n_sl += n
        n_sf += m

    # Gop cac file
    sl_train = pd.concat(
        sl_train_parts,
        ignore_index=True,
    )

    sf_train = pd.concat(
        sf_train_parts,
        ignore_index=True,
    )

    sl_test = pd.concat(
        sl_test_parts,
        ignore_index=True,
    )

    sf_test = pd.concat(
        sf_test_parts,
        ignore_index=True,
    )

    # Chi can bang tap Train, khong can bang tap Test
    sl_train = balance_train(sl_train)
    sf_train = balance_train(sf_train)

    # Tien xu ly rieng Stateless va Stateful
    sl_train, sl_test = preprocess(sl_train, sl_test)
    sf_train, sf_test = preprocess(sf_train, sf_test)

    W = pd.DataFrame(windows)

    if W.empty:
        raise ValueError(f"Khong tao duoc cua so Test cho {scenario}")

    if W[["a0", "a1", "b0", "b1"]].isna().any().any():
        raise ValueError("Thong tin vi tri cua so co gia tri rong.")

    print(
        f"Train Stateless: {len(sl_train):,} | "
        f"Test Stateless: {len(sl_test):,}"
    )

    print(
        f"Train Stateful : {len(sf_train):,} | "
        f"Test Stateful : {len(sf_test):,}"
    )

    print(
        f"So cua so Test : {len(W):,} "
        f"(Attack={(W.label == 1).sum():,}, "
        f"Benign={(W.label == 0).sum():,})"
    )

    return sl_train, sl_test, sf_train, sf_test, W


# =====================================================
# MODELS
# =====================================================

def make_models():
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
                probability=True,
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


def fit_model(model_name, X, y):
    model = make_models()[model_name]

    # SVM gioi han toi da 20.000 mau Train
    if model_name == "SVM" and len(X) > SVM_SAMPLE:
        indices = np.arange(len(y))

        selected, _ = train_test_split(
            indices,
            train_size=SVM_SAMPLE,
            random_state=SEED,
            stratify=y,
        )

        X = X.iloc[selected]
        y = y.iloc[selected]

    return model.fit(X, y)


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) else 0

    return {
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ) * 100,

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ) * 100,

        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ) * 100,

        "accuracy": accuracy_score(
            y_true, y_pred
        ) * 100,

        "fpr": fpr * 100,

        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }


# =====================================================
# HYBRID DECISION
# =====================================================

def hybrid_decision(p, q, variant):
    """
    p: xac suat Attack cua cac goi Stateless trong cua so
    q: xac suat Attack cua cac mau Stateful duoc anh xa
    """

    if len(p) == 0:
        raise ValueError("Cua so Stateless rong.")

    if len(q) == 0:
        raise ValueError("Cua so Stateful rong.")

    n_attack = int((p >= HIGH).sum())

    attack_ratio = n_attack / len(p)

    suspicious_ratio = (
        ((p >= LOW) & (p < HIGH)).sum() / len(p)
    )

    sf_decision = int(q.mean() > 0.5)

    # Bien the 1: Dien giai quy tac paper
    if variant == "paper":

        if n_attack >= 1:
            return 1, False

        if suspicious_ratio > DELTA:
            return sf_decision, True

        return 0, False

    # Bien the 2: Quy tac ratio
    if variant == "ratio":

        if attack_ratio > DELTA:
            return 1, False

        if (p >= LOW).mean() > DELTA:
            return sf_decision, True

        return 0, False

    # Baseline Stateless
    if variant == "sl_only":
        return int(p.mean() > 0.5), False

    # Baseline Stateful
    if variant == "sf_only":
        return sf_decision, False

    raise ValueError(f"Variant khong hop le: {variant}")


# =====================================================
# RUN ONE SCENARIO
# =====================================================

def run(scenario, model_names):

    print(f"\n{'=' * 65}")
    print(f"HYBRID: {scenario.upper()}")
    print(f"{'=' * 65}")

    sl_train, sl_test, sf_train, sf_test, W = build(scenario)

    X_sl_train = sl_train.drop(columns=["label"])
    y_sl_train = sl_train["label"]

    X_sf_train = sf_train.drop(columns=["label"])
    y_sf_train = sf_train["label"]

    X_sl_test = sl_test.drop(columns=["label"])
    X_sf_test = sf_test.drop(columns=["label"])

    y_windows = W["label"].to_numpy()

    # Tao tap Test can bang 60/40 de so sanh voi cac ket qua
    # tren tap can bang. Van giu danh gia tren toan bo Test.
    attack_idx = np.where(y_windows == 1)[0]
    benign_idx = np.where(y_windows == 0)[0]

    rng = np.random.default_rng(SEED)

    if len(attack_idx) == 0 or len(benign_idx) == 0:
        raise ValueError("Test phai co ca Attack va Benign windows.")

    selected_benign = rng.choice(
        benign_idx,
        size=min(
            len(benign_idx),
            round(len(attack_idx) * 1.5),
        ),
        replace=False,
    )

    balanced_idx = np.sort(
        np.concatenate([attack_idx, selected_benign])
    )

    print(
        f"Test tu nhien: {len(W):,} windows | "
        f"Attack={len(attack_idx):,} | "
        f"Benign={len(benign_idx):,}"
    )

    print(
        f"Test can bang: {len(balanced_idx):,} windows "
        f"(Attack={len(attack_idx):,}, "
        f"Benign={len(selected_benign):,})"
    )

    variants = ["paper", "ratio", "sl_only", "sf_only"]

    rows = []

    for model_name in model_names:

        if model_name not in MODEL_NAMES:
            raise ValueError(f"Mo hinh khong hop le: {model_name}")

        start = time.time()

        # Layer 1: Stateless
        model_sl = fit_model(
            model_name,
            X_sl_train,
            y_sl_train,
        )

        # Layer 2: Stateful
        model_sf = fit_model(
            model_name,
            X_sf_train,
            y_sf_train,
        )

        p1 = model_sl.predict_proba(X_sl_test)[:, 1]
        p2 = model_sf.predict_proba(X_sf_test)[:, 1]

        predictions = {
            variant: [] for variant in variants
        }

        layer2_count = {
            "paper": 0,
            "ratio": 0,
        }

        # Du doan tung cua so
        for w in W.itertuples():

            p = p1[w.a0:w.a1]
            q = p2[w.b0:w.b1]

            for variant in variants:

                decision, used_layer2 = hybrid_decision(
                    p,
                    q,
                    variant,
                )

                predictions[variant].append(decision)

                if used_layer2:
                    layer2_count[variant] += 1

        elapsed = time.time() - start

        # Danh gia tren Test tu nhien va Test can bang
        for variant in variants:

            pred = np.asarray(
                predictions[variant],
                dtype=int,
            )

            # Toan bo Test tu nhien
            natural_metrics = calculate_metrics(
                y_windows,
                pred,
            )

            # Tap Test can bang 60/40
            balanced_metrics = calculate_metrics(
                y_windows[balanced_idx],
                pred[balanced_idx],
            )

            layer2_pct = np.nan

            if variant in layer2_count:
                layer2_pct = (
                    100 * layer2_count[variant] / len(W)
                )

            result = {
                "scenario": scenario,
                "model": model_name,
                "variant": variant,

                "windows_natural": len(W),
                "windows_balanced": len(balanced_idx),

                "layer2_count": (
                    layer2_count.get(variant, 0)
                    if variant in layer2_count
                    else np.nan
                ),

                "layer2_pct": layer2_pct,

                # Chi so tren Test tu nhien
                **{
                    f"{key}_natural": value
                    for key, value in natural_metrics.items()
                },

                # Chi so tren Test can bang
                **{
                    f"{key}_balanced": value
                    for key, value in balanced_metrics.items()
                },

                "seconds": round(elapsed, 1),
            }

            rows.append(result)

        print(
            f"\n{model_name} hoan thanh "
            f"({elapsed:.1f}s)",
            flush=True,
        )

        for variant in variants:

            r = rows[-4 + variants.index(variant)]

            print(
                f"  {variant:8s} "
                f"F1_natural={r['f1_natural']:.2f}% "
                f"Acc_natural={r['accuracy_natural']:.2f}% "
                f"FPR_natural={r['fpr_natural']:.2f}% "
                f"F1_balanced={r['f1_balanced']:.2f}% "
                f"Layer2={r['layer2_pct']}",
                flush=True,
            )

    return rows


# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    if len(sys.argv) > 1:
        models = sys.argv[1].split(",")
    else:
        models = MODEL_NAMES

    invalid = set(models) - set(MODEL_NAMES)

    if invalid:
        raise ValueError(f"Mo hinh khong hop le: {sorted(invalid)}")

    all_rows = []

    for scenario in ("light", "heavy"):
        all_rows.extend(
            run(scenario, models)
        )

    df = pd.DataFrame(all_rows).round(2)

    tag = "_".join(models) if len(sys.argv) > 1 else "all"

    output_file = OUT / f"hybrid_results_{tag}.csv"

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("HOAN THANH DANH GIA HYBRID")
    print(f"Da luu: {output_file}")
    print("=" * 65)
