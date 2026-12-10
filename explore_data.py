#Dataset exploration: class balance, sample faces, pixel stats, duplicate check.

import argparse
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fer import CLASSES
from fer.data import class_counts, image_hashes, load_split, prepare_data
from fer.utils import save_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="reports/data")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tr_x, tr_y, _ = load_split(args.data_dir, "train")
    te_x, te_y, _ = load_split(args.data_dir, "test")

    #duplicates
    tr_h, te_h = image_hashes(tr_x), image_hashes(te_x)
    tr_dupe_groups = [n for n in Counter(tr_h).values() if n > 1]
    cross = set(tr_h) & set(te_h)
    conflicting = 0
    by_hash = {}
    for h, y in zip(tr_h, tr_y):
        by_hash.setdefault(h, set()).add(int(y))
    conflicting = sum(1 for s in by_hash.values() if len(s) > 1)
    blank = int((tr_x.std(axis=(1, 2)) < 1).sum() + (te_x.std(axis=(1, 2)) < 1).sum())

    data = prepare_data(args.data_dir, args.val_frac, args.seed)
    counts = {s: class_counts(data[s][1]).tolist() for s in ["train", "val", "test"]}

    summary = {
        "original_train": int(len(tr_y)), "original_test": int(len(te_y)),
        "split_sizes": {s: int(len(data[s][1])) for s in ["train", "val", "test"]},
        "class_counts": {s: dict(zip(CLASSES, c)) for s, c in counts.items()},
        "imbalance_ratio_max_min_train": round(max(counts["train"]) / min(counts["train"]), 2),
        "train_duplicate_groups": len(tr_dupe_groups),
        "train_images_in_duplicate_groups": int(sum(tr_dupe_groups)),
        "train_duplicate_groups_with_conflicting_labels": conflicting,
        "unique_images_shared_by_train_and_test": len(cross),
        "train_images_removed_as_test_duplicates": data["n_test_dups_removed"],
        "near_blank_images": blank,
        "pixel_mean": round(float(tr_x.mean() / 255), 4),
        "pixel_std": round(float(tr_x.std() / 255), 4),
    }
    save_json(summary, out / "summary.json")

    #class distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CLASSES))
    for k, s in enumerate(["train", "val", "test"]):
        bars = ax.bar(x + (k - 1) * 0.27, counts[s], width=0.27, label=s)
        if s == "train":
            ax.bar_label(bars, fontsize=7)
    ax.set_xticks(x, CLASSES)
    ax.set_ylabel("images")
    ax.set_title("FER-2013 class distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "class_distribution.png", dpi=120)
    plt.close(fig)

    #sample grid
    rng = np.random.default_rng(args.seed)
    n = 8
    fig, axes = plt.subplots(len(CLASSES), n, figsize=(n * 1.2, len(CLASSES) * 1.3))
    for r, c in enumerate(CLASSES):
        idx = rng.choice(np.flatnonzero(tr_y == r), n, replace=False)
        for k, i in enumerate(idx):
            axes[r, k].imshow(tr_x[i], cmap="gray")
            axes[r, k].axis("off")
        axes[r, 0].set_title(c, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "samples.png", dpi=120)
    plt.close(fig)

    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
