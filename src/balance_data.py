from pathlib import Path
import shutil
from datetime import datetime
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "processed"
OUTPUT = ROOT / "balanced"

FILES = [
    "light_stateless.csv",
    "light_stateful.csv",
    "heavy_stateless.csv",
    "heavy_stateful.csv",
]

RANDOM_STATE = 42
ATTACK_RATIO = 0.40
BENIGN_RATIO = 0.60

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

        labels = set(df["label"].dropna().unique())
        if not labels.issubset({0, 1}):
            raise ValueError(f"{filename}: label phải chỉ gồm 0 và 1, nhận được {labels}")

        attack = df[df["label"] == 1]
        benign = df[df["label"] == 0]

        if len(attack) == 0 or len(benign) == 0:
            raise ValueError(f"{filename}: thiếu lớp Attack hoặc Benign")

        # Paper, Section VI-B: benign/attack = 60/40 for every dataset pair.
        target_benign = round(len(attack) * BENIGN_RATIO / ATTACK_RATIO)
        if len(benign) < target_benign:
            raise ValueError(
                f"{filename}: không đủ Benign để đạt 60/40. "
                f"Cần {target_benign:,}, hiện có {len(benign):,}"
            )

        benign_sample = benign.sample(
            n=target_benign,
            replace=False,
            random_state=RANDOM_STATE
        )

        result = pd.concat([attack, benign_sample], ignore_index=True)
        result = result.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

        attack_count = int((result["label"] == 1).sum())
        benign_count = int((result["label"] == 0).sum())
        total = len(result)

        attack_pct = attack_count / total * 100
        benign_pct = benign_count / total * 100

        result.to_csv(OUTPUT / filename, index=False)

        print(f"Attack : {attack_count:,} ({attack_pct:.2f}%)")
        print(f"Benign : {benign_count:,} ({benign_pct:.2f}%)")
        print(f"Total  : {total:,}")
        print(f"Saved  : {OUTPUT / filename}")

if __name__ == "__main__":
    main()
