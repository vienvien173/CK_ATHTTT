"""Chan doan du lieu: so vector dac trung duy nhat, ty le trung giua 2 lop, tran ly thuyet cua do chinh xac."""
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parent.parent
lines = []
for name in ["light_stateless", "light_stateful", "heavy_stateless", "heavy_stateful"]:
    tr = pd.read_csv(ROOT / "preprocessed" / f"{name}_train.csv"); te = pd.read_csv(ROOT / "preprocessed" / f"{name}_test.csv")
    feats = [c for c in tr.columns if c != "label"]; al = pd.concat([tr, te])
    g = al.groupby(feats)["label"].agg(["mean", "size"])
    ceiling = (np.maximum(g["mean"], 1 - g["mean"]) * g["size"]).sum() / g["size"].sum()
    both = ((g["mean"] > 0) & (g["mean"] < 1))
    lines.append(f"{name:16s} dong={len(al):7d} vector_duy_nhat={len(g):6d} vector_xuat_hien_o_ca_2_lop={both.sum():5d} "
                 f"tran_ly_thuyet={ceiling*100:.2f}%")
out = ROOT / "results" / "diagnosis.txt"; out.write_text("\n".join(lines), encoding="utf-8"); print("\n".join(lines))
