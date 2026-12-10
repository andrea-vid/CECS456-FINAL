#Data loading, train/val splitting, and augmentation for FER-2013.

import hashlib
from pathlib import Path

import numpy as np
import torch

from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T
from . import CLASSES

CACHE_DIR = Path("cache")


def load_split(data_dir, split):
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{split}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return z["images"], z["labels"], z["paths"]

    images, labels, paths = [], [], []
    for label, cls in enumerate(CLASSES):
        for p in sorted((Path(data_dir) / split / cls).glob("*")):
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            img = Image.open(p).convert("L")
            if img.size != (48, 48):
                img = img.resize((48, 48))
            images.append(np.asarray(img, dtype=np.uint8))
            labels.append(label)
            paths.append(str(p.relative_to(data_dir)))
    if not images:
        raise FileNotFoundError(f"No images found under {Path(data_dir) / split}")
    images = np.stack(images)
    labels = np.asarray(labels, dtype=np.int64)
    paths = np.asarray(paths)
    np.savez_compressed(cache, images=images, labels=labels, paths=paths)
    return images, labels, paths


def image_hashes(images):
    return np.asarray([hashlib.md5(im.tobytes()).hexdigest() for im in images])


def remove_test_duplicates(train_images, train_labels, train_paths, test_images):
    test_hashes = set(image_hashes(test_images))
    keep = np.asarray([h not in test_hashes for h in image_hashes(train_images)])
    return train_images[keep], train_labels[keep], train_paths[keep], int((~keep).sum())


def train_val_split(images, labels, val_frac=0.1, seed=42):
    groups = image_hashes(images)
    n_splits = max(2, round(1 / val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(images, labels, groups))
    return train_idx, val_idx


def class_counts(labels):
    return np.bincount(labels, minlength=len(CLASSES))


def class_weights(labels, mode="inverse_sqrt"):
    #per-class loss weights to counter class imbalance (normalized to mean 1)
    counts = class_counts(labels).astype(np.float64)
    if mode == "none":
        w = np.ones_like(counts)
    elif mode == "inverse":
        w = 1.0 / counts
    elif mode == "inverse_sqrt":
        w = 1.0 / np.sqrt(counts)
    else:
        raise ValueError(f"unknown class-weight mode: {mode}")
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class GrayToRGB(torch.nn.Module):
    #replicate the single grayscale channel to 3 channels (for ImageNet models)
    def forward(self, x):
        return x.expand(3, -1, -1)


def build_transforms(img_size, channels, mean, std, train):
    ops = []
    if train:
        ops += [
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ]
    ops.append(T.ToDtype(torch.float32, scale=True))
    if img_size != 48:
        ops.append(T.Resize((img_size, img_size), antialias=True))
    if channels == 3:
        ops.append(GrayToRGB())
    ops.append(T.Normalize(mean=mean, std=std))
    if train:
        ops.append(T.RandomErasing(p=0.25, scale=(0.02, 0.12)))
    return T.Compose(ops)


def prepare_data(data_dir, val_frac=0.1, seed=42, drop_test_dups=True):
    #load train/val/test splits exactly the same way for training and evaluation.
    tr_x, tr_y, tr_p = load_split(data_dir, "train")
    te_x, te_y, te_p = load_split(data_dir, "test")
    n_removed = 0
    if drop_test_dups:
        tr_x, tr_y, tr_p, n_removed = remove_test_duplicates(tr_x, tr_y, tr_p, te_x)
    tr_idx, va_idx = train_val_split(tr_x, tr_y, val_frac, seed)
    return {
        "train": (tr_x[tr_idx], tr_y[tr_idx], tr_p[tr_idx]),
        "val": (tr_x[va_idx], tr_y[va_idx], tr_p[va_idx]),
        "test": (te_x, te_y, te_p),
        "n_test_dups_removed": n_removed,
    }


class FERDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = torch.from_numpy(images).unsqueeze(1)  #(N, 1, 48, 48) uint8
        self.labels = torch.from_numpy(labels)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[i]
