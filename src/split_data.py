from pathlib import Path
import shutil
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "balanced"
OUTPUT = ROOT / "split"

FILES = [
    "light_stateless.csv",
    "light_stateful.csv",
    "heavy_stateless.csv",
    "heavy_stateful.csv",
]

TEST_SIZE = 0.30
RANDOM_STATE = 42

def backup_existing(path: Path):
    if path.exists() and any(path.iterdir()):
        backup_root = ROOT / "backups"
        backup_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = backup_root / f"{path.name}_{stamp}"
        shutil.copytree(path, destination)
        print(f"Backup: {destination}")

def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {INPUT}")

    backup_existing(OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    for filename in FILES:
        print(f"\n=== {filename} ===")
        source = INPUT / filename
        if not source.exists():
            raise FileNotFoundError(f"Thiếu dữ liệu đầu vào: {source}")

        df = pd.read_csv(source)
        if "label" not in df.columns:
            raise ValueError(f"{filename}: không có cột label")

        # Paper: shuffle the entire dataset, then split 70/30.
        # No stratify argument is used because the paper does not specify stratification.
        train_df, test_df = train_test_split(
            df,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            shuffle=True,
            stratify=None
        )

        name = Path(filename).stem
        train_path = OUTPUT / f"{name}_train.csv"
        test_path = OUTPUT / f"{name}_test.csv"

        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)

        def counts(part):
            attack = int((part["label"] == 1).sum())
            benign = int((part["label"] == 0).sum())
            return attack, benign

        tr_a, tr_b = counts(train_df)
        te_a, te_b = counts(test_df)

        print(f"Train: {len(train_df):,} | Attack={tr_a:,} | Benign={tr_b:,}")
        print(f"Test : {len(test_df):,} | Attack={te_a:,} | Benign={te_b:,}")
        print(f"Saved: {train_path.name}, {test_path.name}")

if __name__ == "__main__":
    main()
