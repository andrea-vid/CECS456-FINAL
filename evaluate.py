#Evaluate a trained run on the held-out FER-2013 test set.

import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from fer import CLASSES
from fer.data import FERDataset, build_transforms, prepare_data
from fer.models import build_model
from fer.utils import get_device, load_json, save_json, set_seed


@torch.no_grad()
def predict(model, loader, device, tta=False):
    model.eval()
    probs = []
    for x, _ in loader:
        x = x.to(device)
        p = model(x).softmax(1)
        if tta:  # average with the horizontally flipped face
            p = (p + model(torch.flip(x, dims=[3])).softmax(1)) / 2
        probs.append(p.cpu())
    return torch.cat(probs).numpy()


def plot_confusion(cm, path, title):
    cm_norm = cm / cm.sum(1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, mat, fmt, sub in [(axes[0], cm, "d", "counts"), (axes[1], cm_norm, ".2f", "row-normalized (recall)")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(sub)
        thresh = mat.max() / 2
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_examples(images, y_true, y_pred, conf, idx, path, title, per_row=7):
    rows = int(np.ceil(len(idx) / per_row))
    fig, axes = plt.subplots(rows, per_row, figsize=(per_row * 1.9, rows * 2.5))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), idx):
        ax.imshow(images[i], cmap="gray")
        color = "green" if y_true[i] == y_pred[i] else "red"
        ax.set_title(f"T: {CLASSES[y_true[i]]}\nP: {CLASSES[y_pred[i]]} ({conf[i]:.2f})", fontsize=8, color=color)
    fig.suptitle(title)
    fig.tight_layout(h_pad=1.5)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pick_examples(y_true, y_pred, correct, rng, per_class=2):
    #Up to `per_class` random examples for each true class, correct or incorrect.
    mask = (y_true == y_pred) == correct
    idx = []
    for c in range(len(CLASSES)):
        cand = np.flatnonzero(mask & (y_true == c))
        idx += rng.choice(cand, size=min(per_class, len(cand)), replace=False).tolist()
    return idx


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--data-dir", default=None, help="default: the one used for training")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--tta", action="store_true", help="average predictions with horizontal flip")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    run = Path(args.run_dir)
    cfg = load_json(run / "config.json")
    set_seed(cfg["seed"])
    device = get_device(args.device)

    data = prepare_data(args.data_dir or cfg["data_dir"], cfg["val_frac"], cfg["seed"],
                        drop_test_dups=not cfg["keep_test_dups"])
    images, y_true, paths = data[args.split]
    tf = build_transforms(**cfg["input"], train=False)
    loader = DataLoader(FERDataset(images, y_true, tf), batch_size=256, shuffle=False)

    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    probs = predict(model, loader, device, tta=args.tta)
    y_pred, conf = probs.argmax(1), probs.max(1)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(CLASSES)))

    # Most frequently confused (true -> predicted) pairs, as a share of the true class.
    off = [(cm[i, j], i, j) for i in range(len(CLASSES)) for j in range(len(CLASSES)) if i != j]
    top_confusions = [{"true": CLASSES[i], "pred": CLASSES[j], "count": int(n),
                       "pct_of_true_class": round(float(n / cm[i].sum()), 4)}
                      for n, i, j in sorted(off, reverse=True)[:8]]

    out = run / ("eval" + ("_tta" if args.tta else "") + ("" if args.split == "test" else f"_{args.split}"))
    out.mkdir(exist_ok=True)
    save_json({"model": cfg["model"], "split": args.split, "tta": args.tta, "n": int(len(y_true)),
               "accuracy": acc, "macro_f1": macro_f1, "per_class": report,
               "confusion_matrix": cm.tolist(), "top_confusions": top_confusions}, out / "metrics.json")
    plot_confusion(cm, out / "confusion_matrix.png",
                   f"{cfg['model']} — {args.split} acc {acc:.3f}, macro-F1 {macro_f1:.3f}")

    rng = np.random.default_rng(0)
    plot_examples(images, y_true, y_pred, conf, pick_examples(y_true, y_pred, True, rng),
                  out / "examples_correct.png", f"{cfg['model']}: correct predictions")
    plot_examples(images, y_true, y_pred, conf, pick_examples(y_true, y_pred, False, rng),
                  out / "examples_incorrect.png", f"{cfg['model']}: incorrect predictions")

    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred", "confidence"] + [f"p_{c}" for c in CLASSES])
        for i in range(len(y_true)):
            w.writerow([paths[i], CLASSES[y_true[i]], CLASSES[y_pred[i]], f"{conf[i]:.4f}"]
                       + [f"{v:.4f}" for v in probs[i]])

    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=4))
    print(f"accuracy {acc:.4f}   macro-F1 {macro_f1:.4f}")
    print("top confusions:")
    for c in top_confusions:
        print(f"  {c['true']:>8} -> {c['pred']:<8} {c['count']:4d}  ({c['pct_of_true_class']:.1%} of {c['true']})")
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
