#rain a FER-2013 emotion classifier.

import argparse
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from fer import CLASSES
from fer.data import FERDataset, build_transforms, class_counts, class_weights, prepare_data
from fer.models import MODEL_INPUT, build_model, count_params
from fer.utils import get_device, save_json, set_seed

DEFAULTS = {
    "custom_cnn": {"epochs": 50, "lr": 1e-3, "batch_size": 128},
    "resnet18": {"epochs": 25, "lr": 3e-4, "batch_size": 128},
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODEL_INPUT))
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=None, help="default: runs/<model>")
    p.add_argument("--epochs", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--class-weights", default="inverse_sqrt", choices=["none", "inverse_sqrt", "inverse"])
    p.add_argument("--patience", type=int, default=10, help="early stopping on val macro-F1")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-pretrained", action="store_true", help="resnet18 only: train from scratch")
    p.add_argument("--keep-test-dups", action="store_true",
                   help="keep training images that are exact copies of test images")
    p.add_argument("--subset", type=int, default=0, help="debug: use only N training images")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    for k, v in DEFAULTS[args.model].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    if args.out_dir is None:
        args.out_dir = f"runs/{args.model}"
    return args


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, preds, targets = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            preds.append(logits.argmax(1).cpu())
            targets.append(y.cpu())
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    return {
        "loss": total_loss / len(targets),
        "acc": float((preds == targets).mean()),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
    }


def plot_history(history, path, title):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, label in zip(axes, ["loss", "acc", "macro_f1"], ["Loss", "Accuracy", "Macro-F1"]):
        ax.plot(ep, [h[f"train_{key}"] for h in history], label="train")
        ax.plot(ep, [h[f"val_{key}"] for h in history], label="val")
        ax.set_xlabel("epoch")
        ax.set_title(label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = prepare_data(args.data_dir, args.val_frac, args.seed, drop_test_dups=not args.keep_test_dups)
    tr_x, tr_y, _ = data["train"]
    va_x, va_y, _ = data["val"]
    if args.subset:
        idx = np.random.default_rng(args.seed).permutation(len(tr_y))[: args.subset]
        tr_x, tr_y = tr_x[idx], tr_y[idx]

    print(f"device={device}  train={len(tr_y)}  val={len(va_y)}  test={len(data['test'][1])}  "
          f"(removed {data['n_test_dups_removed']} train images duplicated in test)")
    print("train class counts:", dict(zip(CLASSES, class_counts(tr_y).tolist())))

    cfg = MODEL_INPUT[args.model]
    train_tf = build_transforms(**cfg, train=True)
    eval_tf = build_transforms(**cfg, train=False)
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(FERDataset(tr_x, tr_y, train_tf), shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(FERDataset(va_x, va_y, eval_tf), shuffle=False, **loader_kw)

    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    print(f"model={args.model}  trainable params={count_params(model):,}")

    weights = class_weights(tr_y, args.class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=1, pct_start=0.1)

    save_json({**vars(args), "input": cfg, "device": str(device),
               "class_weights": weights.cpu().tolist(),
               "n_train": int(len(tr_y)), "n_val": int(len(va_y)),
               "n_test_dups_removed": data["n_test_dups_removed"]}, out / "config.json")

    history, best_f1, best_epoch = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, optimizer)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "time_s": round(time.time() - t0, 1),
               **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        flag = ""
        if va["macro_f1"] > best_f1:
            best_f1, best_epoch = va["macro_f1"], epoch
            torch.save(model.state_dict(), out / "best.pt")
            flag = "  *best*"
        print(f"[{epoch:3d}/{args.epochs}] {row['time_s']:5.1f}s  "
              f"train loss {tr['loss']:.3f} acc {tr['acc']:.3f}  |  "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} f1 {va['macro_f1']:.3f}{flag}")
        save_json(history, out / "history.json")
        plot_history(history, out / "learning_curves.png", f"{args.model} learning curves")
        if epoch - best_epoch >= args.patience:
            print(f"early stopping: no val macro-F1 improvement for {args.patience} epochs")
            break

    print(f"best val macro-F1 {best_f1:.4f} at epoch {best_epoch}. Checkpoint: {out / 'best.pt'}")
    print(f"next: python evaluate.py --run-dir {out}")


if __name__ == "__main__":
    main()
