
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT = ROOT / "processed"

OUTPUT.mkdir(exist_ok=True)

COMMON_BENIGN = DATASET / "Benign" / "Benign"

GROUPS = {
    "light": {
        "attack": DATASET / "Attacks light" / "Attacks",
        "benign": DATASET / "Attacks light" / "Benign",
    },
    "heavy": {
        "attack": DATASET / "Attacks heavy" / "Attacks",
        "benign": DATASET / "Attacks heavy" / "Benign",
    },
}

EXPECTED = {
    ("light", "stateless"): (42683, 281164),
    ("light", "stateful"): (11295, 109766),
    ("heavy", "stateless"): (251670, 402767),
    ("heavy", "stateful"): (72028, 156014),
}


def load_csvs(folder, feature_type, label):
    files = sorted(
        f for f in folder.rglob("*.csv")
        if f.name.lower().startswith(feature_type + "_features")
    )

    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy CSV {feature_type} trong {folder}"
        )

    frames = []

    for file in files:
        df = pd.read_csv(file)
        df["label"] = label
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


for scenario, folders in GROUPS.items():
    for feature_type in ("stateless", "stateful"):

        print(f"\n=== {scenario.upper()} {feature_type.upper()} ===")

        attack = load_csvs(
            folders["attack"], feature_type, label=1
        )

        benign_specific = load_csvs(
            folders["benign"], feature_type, label=0
        )

        benign_common = load_csvs(
            COMMON_BENIGN, feature_type, label=0
        )

        benign = pd.concat(
            [benign_specific, benign_common],
            ignore_index=True
        )

        expected_attack, expected_benign = EXPECTED[
            (scenario, feature_type)
        ]

        assert len(attack) == expected_attack, (
            f"Sai số lượng Attack: {len(attack)}"
        )

        assert len(benign) == expected_benign, (
            f"Sai số lượng Benign: {len(benign)}"
        )

        combined = pd.concat(
            [attack, benign],
            ignore_index=True
        )

        output_file = OUTPUT / f"{scenario}_{feature_type}.csv"

        combined.to_csv(output_file, index=False)

        print(f"Attack : {len(attack):,}")
        print(f"Benign : {len(benign):,}")
        print(f"Tổng   : {len(combined):,}")
        print(f"Đã lưu : {output_file.name}")

