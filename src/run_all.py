import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent

parser = argparse.ArgumentParser(
    description="DNS Exfiltration Reproduction Pipeline"
)

parser.add_argument(
    "--figures-only",
    action="store_true",
    help="Chi tao bieu do tu ket qua hien co"
)

parser.add_argument(
    "--no-hybrid",
    action="store_true"
)

parser.add_argument(
    "--no-cross-dataset",
    action="store_true"
)

args = parser.parse_args()

if args.figures_only:
    steps = ["generate_figures.py"]
else:
    steps = [
        "build_data.py",
        "balance_data.py",
        "split_data.py",
        "preprocess_data.py",
        "train_all.py",
        "diagnose_data.py",
    ]

    if not args.no_hybrid:
        steps.append("hybrid.py")

    steps.append("fine_tuning.py")

    if not args.no_cross_dataset:
        steps.append("cross_dataset.py")

    steps.append("generate_figures.py")

for step in steps:
    if not (SRC / step).is_file():
        sys.exit(f"Khong tim thay file: {step}")

start = time.perf_counter()

for index, step in enumerate(steps, 1):
    print(
        f"\n[{index}/{len(steps)}] {step}",
        flush=True
    )

    t0 = time.perf_counter()

    result = subprocess.run(
        [sys.executable, "-u", str(SRC / step)],
        cwd=ROOT
    )

    if result.returncode != 0:
        sys.exit(f"Loi o buoc: {step}")

    elapsed = time.perf_counter() - t0
    print(f"Hoan thanh: {elapsed:.2f}s")

print("\n========== DONE ==========")
print(f"Tong thoi gian: {time.perf_counter() - start:.2f}s")