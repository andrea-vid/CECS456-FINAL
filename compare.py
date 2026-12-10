#Compare trained models side by side (after running train.py and evaluate.py for each).

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fer import CLASSES
from fer.utils import load_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["runs/custom_cnn", "runs/resnet18"])
    p.add_argument("--eval-name", default="eval", help="eval subfolder to read (e.g. eval_tta)")
    p.add_argument("--out-dir", default="reports")
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)

    rows, per_class, recall, histories = [], {}, {}, {}
    for r in map(Path, args.runs):
        m = load_json(r / args.eval_name / "metrics.json")
        h = load_json(r / "history.json")
        cfg = load_json(r / "config.json")
        best = max(h, key=lambda e: e["val_macro_f1"])
        name = r.name  #run folder so two runs of the same model stay distinct
        histories[name] = h
        per_class[name] = {c: m["per_class"][c]["f1-score"] for c in CLASSES}
        recall[name] = {c: m["per_class"][c]["recall"] for c in CLASSES}
        rows.append(f"| {name} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {best['val_macro_f1']:.4f} "
                    f"| {best['epoch']}/{len(h)} | {sum(e['time_s'] for e in h) / 60:.1f} |")

    lines = ["# Model comparison (test set)", "",
             "| run | test acc | test macro-F1 | best val macro-F1 | best epoch / trained | train time (min) |",
             "|---|---|---|---|---|---|", *rows, "", "## Per-class F1", "",
             "| class | " + " | ".join(per_class) + " |", "|---|" + "---|" * len(per_class)]
    for c in CLASSES:
        lines.append(f"| {c} | " + " | ".join(f"{per_class[n][c]:.3f}" for n in per_class) + " |")
    lines += ["", "## Per-class recall", "",
              "| class | " + " | ".join(recall) + " |", "|---|" + "---|" * len(recall)]
    for c in CLASSES:
        lines.append(f"| {c} | " + " | ".join(f"{recall[n][c]:.3f}" for n in recall) + " |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, h in histories.items():
        ep = [e["epoch"] for e in h]
        axes[0].plot(ep, [e["val_loss"] for e in h], label=f"{name} val")
        axes[0].plot(ep, [e["train_loss"] for e in h], "--", alpha=0.6, label=f"{name} train")
        axes[1].plot(ep, [e["val_macro_f1"] for e in h], label=f"{name} val")
        axes[1].plot(ep, [e["train_macro_f1"] for e in h], "--", alpha=0.6, label=f"{name} train")
    for ax, t in zip(axes, ["Loss", "Macro-F1"]):
        ax.set_title(t)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curves_comparison.png", dpi=120)
    print(f"saved to {out}/")


if __name__ == "__main__":
    main()
