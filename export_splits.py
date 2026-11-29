# -*- coding: utf-8 -*-
"""Export the exact train/val/test assignment of each dataset.

Run this on the machine where the data live (the AutoDL container), then upload
the three CSVs to the GitHub repository under splits/.

    python export_splits.py --lang sinhala --out splits
    python export_splits.py --lang tamil   --out splits
    python export_splits.py --lang bengali --out splits

Each output file has three columns: id, label, split.
  id    : 0-based row index in the preprocessed corpus
  label : 0 = negative, 1 = neutral, 2 = positive
  split : train / val / test
"""
import argparse
import csv
import os

import pandas as pd

LABEL_MAP = {0: 0, 1: 1, 2: 2}


def write(path, ids, labels, splits):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "split"])
        for i, y, s in zip(ids, labels, splits):
            w.writerow([i, y, s])
    print(f"-> {path}  ({len(ids)} rows)")


def sinhala(out):
    # Mirrors src/data_loader.py: nested torch random_split with config.SEED.
    import torch

    csv_path = os.environ.get(
        "SINHALA_CSV",
        "data/adjusted_data_19875.csv",
    )
    seed = 72
    test_ratio = 0.8      # TRAIN_TEST_SPLIT
    val_split = 0.8125    # TRAIN_VAL_SPLIT

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    n = len(df)
    train_val_size = int(test_ratio * n)
    test_size = n - train_val_size

    g1 = torch.Generator().manual_seed(seed)
    perm1 = torch.randperm(n, generator=g1).tolist()
    train_val_idx = perm1[:train_val_size]
    test_idx = perm1[train_val_size:]

    train_size = int(val_split * train_val_size)
    val_size = train_val_size - train_size
    g2 = torch.Generator().manual_seed(seed)
    perm2 = torch.randperm(train_val_size, generator=g2).tolist()
    train_idx = [train_val_idx[k] for k in perm2[:train_size]]
    val_idx = [train_val_idx[k] for k in perm2[train_size:]]

    label_col = "label_id" if "label_id" in df.columns else "label"
    ids = list(range(n))
    labels = [int(v) for v in df[label_col].tolist()]
    splits = ["train"] * n
    for i in val_idx:
        splits[i] = "val"
    for i in test_idx:
        splits[i] = "test"

    print(f"Sinhala: {n} rows -> {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    write(os.path.join(out, "sinhala.csv"), ids, labels, splits)


def from_files(out, name, train_csv, dev_csv, test_csv):
    ids, labels, splits = [], [], []
    for path, split in ((train_csv, "train"), (dev_csv, "val"), (test_csv, "test")):
        df = pd.read_csv(path, encoding="utf-8-sig")
        col = "label_id" if "label_id" in df.columns else "label"
        for k, v in enumerate(df[col].tolist()):
            ids.append(k)
            labels.append(int(v))
            splits.append(split)
        print(f"  {split:5s} {path} -> {len(df)}")
    write(os.path.join(out, f"{name}.csv"), ids, labels, splits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["sinhala", "tamil", "bengali"])
    ap.add_argument("--out", default="splits")
    args = ap.parse_args()

    if args.lang == "sinhala":
        sinhala(args.out)
    elif args.lang == "tamil":
        from_files(args.out, "tamil",
                   "dataset/train.csv", "dataset/dev.csv", "dataset/test.csv")
    else:
        from_files(args.out, "bengali",
                   "data/train_split.csv", "data/dev_split.csv", "data/test_unified.csv")


if __name__ == "__main__":
    main()
